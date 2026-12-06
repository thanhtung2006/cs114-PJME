"""Baseline, file dự báo, metric và ghi kết quả, dùng chung cho mọi model (mục 4.4, 4.5 của docs).

`clean` là bảng sạch từ `preprocess.load_clean`, index là nhãn ĐÃ TRỪ 1 GIỜ.
Chỉ tính metric trên test qua `evaluate`, sau khi đã chốt hết các model.
"""

import io
import json
import math
import os
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.calendar_features import make_calendar_features
from src.make_samples import get_target_days

METRICS = ["mape", "mae", "rmse"]
METRIC_COLS = ["group", "value", "n_days", "n_hours", *METRICS]
TEST_METRICS_COLS = ["run_time", "git_commit", "model", "seed", *METRIC_COLS]


class LockedTestError(RuntimeError):
    """Chưa đủ điều kiện để đánh giá trên test."""


# ----------------------------------------------------------------- Baseline
def seasonal_naive(clean: pd.DataFrame, days: pd.DatetimeIndex, cfg=settings) -> np.ndarray:
    """Dự báo naive ŷ(t) = tải(t − 168 giờ); shape (N, HORIZON), đơn vị MW."""
    days = pd.DatetimeIndex(days)
    hours = np.arange(cfg.HORIZON) - cfg.LOOKBACK
    labels = days.to_numpy()[:, None] + hours * np.timedelta64(1, "h")
    values = clean[cfg.LOAD_COL].reindex(labels.ravel()).to_numpy()
    if np.isnan(values).any():
        raise ValueError(f"Thiếu tải trễ {cfg.LOOKBACK} giờ cho {np.isnan(values).sum()} giờ.")
    return values.reshape(labels.shape)


# ------------------------------------------------------------- File dự báo
def _check_model(model: str, cfg) -> None:
    """Báo lỗi nếu tên model không có trong config."""
    if model not in cfg.MODEL_NAMES:
        raise ValueError(f"model = {model!r}, cần một trong {cfg.MODEL_NAMES}.")


def _check_split(split: str, cfg) -> None:
    """Báo lỗi nếu tập không phải tập đánh giá."""
    if split not in cfg.EVAL_SPLITS:
        raise ValueError(f"split = {split!r}, cần một trong {cfg.EVAL_SPLITS}.")


def prediction_path(model: str, split: str, seed: int | None = None, cfg=settings) -> Path:
    """Đường dẫn file dự báo: <model>_<split>[_seed<k>].csv."""
    _check_model(model, cfg)
    _check_split(split, cfg)
    suffix = "" if seed is None else f"_seed{seed}"
    return cfg.PREDICTIONS_DIR / f"{model}_{split}{suffix}.csv"


def save_predictions(
    pred: pd.DataFrame,
    model: str,
    split: str,
    clean: pd.DataFrame,
    seed: int | None = None,
    cfg=settings,
) -> Path:
    """Kiểm tra bảng dự báo rồi ghi ra file; trả về đường dẫn."""
    path = prediction_path(model, split, seed, cfg)
    check_predictions(pred, split, clean, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = pred.to_csv(index=False, date_format=cfg.RAW_DATETIME_FORMAT, lineterminator="\n")
    # Ghi ra file tạm rồi mới thay, để lỗi giữa chừng không làm hỏng file cũ
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(text.encode("utf-8"))
    os.replace(tmp_path, path)
    return path


def load_predictions(path: Path, cfg=settings) -> pd.DataFrame:
    """Đọc một file dự báo."""
    pred = pd.read_csv(path, float_precision="round_trip")
    time_col = cfg.PRED_COLS[0]
    pred[time_col] = pd.to_datetime(pred[time_col], format=cfg.RAW_DATETIME_FORMAT)
    return pred


def _examples(labels: pd.DatetimeIndex) -> str:
    """Vài nhãn đầu tiên, để in trong thông báo lỗi."""
    return ", ".join(str(label) for label in labels[:3])


def check_predictions(pred: pd.DataFrame, split: str, clean: pd.DataFrame, cfg=settings) -> None:
    """Kiểm tra bảng dự báo của một tập; báo lỗi nếu sai. Không tính metric nào."""
    _check_split(split, cfg)
    if list(pred.columns) != cfg.PRED_COLS:
        raise ValueError(f"Cột của bảng dự báo là {list(pred.columns)}, cần {cfg.PRED_COLS}.")
    time_col, true_col, pred_col = cfg.PRED_COLS
    if not pd.api.types.is_datetime64_dtype(pred[time_col]):
        raise ValueError(f"Cột {time_col} phải là kiểu thời gian, không có múi giờ.")

    n_bad = int(pred[time_col].isna().sum())
    for column in (true_col, pred_col):
        n_bad += int((~np.isfinite(pred[column].to_numpy(dtype="float64"))).sum())
    if n_bad:
        raise ValueError(f"Bảng dự báo có {n_bad} giá trị NaN hoặc vô cực.")

    labels = pd.DatetimeIndex(pred[time_col])
    days = get_target_days(clean, cfg).days[split]
    hours = np.arange(cfg.HORIZON) * np.timedelta64(1, "h")
    expected = pd.DatetimeIndex((days.to_numpy()[:, None] + hours).ravel())
    duplicated = labels[labels.duplicated()]
    if len(duplicated):
        raise ValueError(f"Trùng {len(duplicated)} nhãn thời gian, ví dụ: {_examples(duplicated)}.")
    missing, extra = expected.difference(labels), labels.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"Tập {split} cần {len(expected)} nhãn thời gian ({cfg.HORIZON} x {len(days)} ngày). "
            f"Thiếu {len(missing)} nhãn ({_examples(missing)}), "
            f"thừa {len(extra)} nhãn ({_examples(extra)})."
        )

    actual = clean[cfg.LOAD_COL].reindex(labels).to_numpy()
    is_wrong = np.abs(pred[true_col].to_numpy() - actual) > cfg.Y_TRUE_TOL_MW
    if is_wrong.any():
        raise ValueError(
            f"{true_col} khác file sạch ở {is_wrong.sum()} giờ (có thể bị lệch vị trí), "
            f"ví dụ: {_examples(labels[is_wrong])}."
        )

    low, high = cfg.PRED_MW_RANGE
    out_of_range = ~pred[pred_col].between(low, high).to_numpy()
    if out_of_range.any():
        raise ValueError(
            f"{pred_col} nằm ngoài khoảng {low}–{high} MW ở {out_of_range.sum()} giờ. "
            "Kiểm tra xem đã inverse-transform về MW chưa."
        )


# -------------------------------------------------------- Chặn đánh giá test
def _check_models_final(model: str, cfg) -> None:
    """Báo lỗi nếu chưa chốt hết các model cần thiết, hoặc chưa chốt model đang xét."""
    required = list(cfg.TEST_GATE_MODELS)
    if model != "naive" and model not in required:   # naive không có gì để tune
        required.append(model)
    not_final = [name for name in required if name not in cfg.FINAL_MODELS]
    if not_final:
        raise LockedTestError(
            f"Chưa được xem test: chưa chốt cấu hình của {not_final} trong FINAL_MODELS "
            "(config/settings.py). Xem mục 4.5 của docs."
        )


def _check_test_unlocked(model: str | None, allow_test: bool, cfg) -> None:
    """Kiểm tra cả hai lớp chặn test."""
    if allow_test is not True or model is None:
        raise LockedTestError(
            "Chưa được xem test: phải truyền model=... và allow_test=True. "
            "Chỉ làm việc này sau khi đã chốt hết các model (mục 4.5 của docs)."
        )
    _check_model(model, cfg)
    _check_models_final(model, cfg)


# ------------------------------------------------------------------- Metric
def _metric_row(group: str, value: str, scored: pd.DataFrame) -> dict:
    """Tính metric trên tất cả các giờ của một nhóm."""
    error = scored["y_true"] - scored["y_pred"]
    return {
        "group": group,
        "value": value,
        "n_days": scored.index.normalize().nunique(),
        "n_hours": len(scored),
        "mape": (error.abs() / scored["y_true"]).mean() * 100,
        "mae": error.abs().mean(),
        "rmse": math.sqrt((error**2).mean()),
    }


def _compute_metrics(
    pred: pd.DataFrame, clean: pd.DataFrame, cfg, with_report_year: bool
) -> pd.DataFrame:
    """Tính metric theo các nhóm ở mục 4.4. Không gọi trực tiếp, hãy dùng `evaluate`."""
    table = pred.set_axis(["datetime", "y_true", "y_pred"], axis=1).set_index("datetime")
    table = table.sort_index()
    n_days = table.index.normalize().nunique()

    # Loại giờ imputed trước khi chia nhóm, nên không nhóm nào dùng các giờ này
    imputed = clean[cfg.IMPUTED_COL].reindex(table.index)
    scored = table[imputed == cfg.IMPUTED_ORIGINAL]
    if scored.empty or (scored["y_true"] <= 0).any():
        raise ValueError("Không có giờ nào để tính metric, hoặc có y_true <= 0.")
    index, day = scored.index, scored.index.normalize()
    calendar = make_calendar_features(index)
    is_holiday = calendar["is_holiday"].to_numpy() == 1
    is_special = (calendar[cfg.SPECIAL_DAY_COLS] == 1).any(axis=1).to_numpy()

    # Ngày cao điểm: nếu đỉnh bằng nhau thì chọn ngày sớm hơn (keep="first")
    n_peak = math.ceil(cfg.PEAK_DAY_FRACTION * n_days)
    daily_peak = scored["y_true"].groupby(day).max()
    peak_days = daily_peak.nlargest(n_peak, keep="first").index

    groups = [("overall", "all", np.ones(len(scored), dtype=bool))]
    if with_report_year:
        groups.append(("year", str(cfg.REPORT_YEAR), index.year == cfg.REPORT_YEAR))
    groups += [("hour", str(hour), index.hour == hour) for hour in range(cfg.HORIZON)]
    groups += [("season", name, index.month.isin(months)) for name, months in cfg.SEASONS.items()]
    groups += [("day_type", "holiday", is_holiday), ("day_type", "normal", ~is_holiday)]
    groups.append(("special_days", "holiday_or_flag", is_special))
    groups.append(("peak_days", f"top_{cfg.PEAK_DAY_FRACTION * 100:g}pct", day.isin(peak_days)))

    rows = [_metric_row(group, value, scored[mask]) for group, value, mask in groups if mask.any()]
    return pd.DataFrame(rows, columns=METRIC_COLS)


def evaluate(
    pred: pd.DataFrame,
    split: str,
    clean: pd.DataFrame,
    cfg=settings,
    *,
    model: str | None = None,
    allow_test: bool = False,
) -> pd.DataFrame:
    """Kiểm tra bảng dự báo rồi trả về bảng metric theo từng nhóm.

    Với split="test": phải truyền model, allow_test=True và đã chốt hết các model.
    """
    _check_split(split, cfg)
    if split == "test":
        _check_test_unlocked(model, allow_test, cfg)
    check_predictions(pred, split, clean, cfg)
    return _compute_metrics(pred, clean, cfg, with_report_year=split == "test")


# -------------------------------------------------------------- Ghi kết quả
def _run_git(args: list[str], cfg) -> bytes | None:
    """Chạy một lệnh git tại thư mục gốc của repo; trả về None nếu không chạy được."""
    try:
        result = subprocess.run(["git", *args], cwd=cfg.ROOT, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout


def get_git_commit(cfg=settings, env=os.environ) -> str:
    """Lấy commit hash; thêm '-dirty' nếu còn thay đổi chưa commit ngoài results/ và predictions/."""
    commit = _run_git(["rev-parse", "HEAD"], cfg)
    if commit:
        changes = _run_git(
            ["status", "--porcelain", "--", ".", ":(exclude)results", ":(exclude)predictions"], cfg
        )
        return commit.decode("ascii").strip() + ("" if changes == b"" else "-dirty")
    if env.get(cfg.ENV_GIT_COMMIT):
        return env[cfg.ENV_GIT_COMMIT]
    warnings.warn(
        f"Không đọc được git commit, sẽ ghi 'unknown'. Nên đặt biến môi trường {cfg.ENV_GIT_COMMIT}.",
        stacklevel=2,
    )
    return "unknown"


def _to_json(config: dict) -> str:
    """Đổi cấu hình thành JSON có thứ tự key cố định; chấp nhận số kiểu numpy."""

    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Không lưu được giá trị kiểu {type(value).__name__} trong config.")

    return json.dumps(config, sort_keys=True, ensure_ascii=False, default=convert)


def _get_metric(metrics: pd.DataFrame, group: str) -> pd.Series:
    """Lấy dòng metric duy nhất của một nhóm."""
    rows = metrics[metrics["group"] == group]
    if len(rows) != 1:
        raise ValueError(f"Bảng metric cần đúng 1 dòng '{group}', hiện có {len(rows)}.")
    return rows.iloc[0]


def _read_result_rows(path: Path, cfg) -> str:
    """Đọc phần dữ liệu của một file kết quả; báo lỗi nếu header sai tên hoặc sai thứ tự cột."""
    header, _, body = path.read_text(encoding="utf-8").partition("\n")
    if header.split(",") != cfg.RESULT_COLS:
        raise ValueError(f"Header của {path.name} không khớp RESULT_COLS trong config.")
    return body if not body or body.endswith("\n") else body + "\n"


def log_result(
    model: str,
    config: dict,
    val_metrics: pd.DataFrame,
    *,
    loss: str | None,
    seed: int | None,
    n_configs: int,
    train_seconds: float,
    hardware: str,
    test_metrics: pd.DataFrame | None = None,
    results_dir: Path | None = None,
    cfg=settings,
) -> dict:
    """Thêm 1 dòng vào results/<model>.csv và trả về dòng đó.

    `val_metrics` và `test_metrics` là bảng trả về từ `evaluate`. `config` gồm mọi tham số
    đã tune, kể cả "loss" (naive thì dùng {}), và không gồm seed.
    """
    _check_model(model, cfg)
    if config.get("loss") != loss:   # để so cấu hình đã chốt thì so được cả loss
        raise ValueError(f"config['loss'] = {config.get('loss')!r} phải giống loss = {loss!r}.")
    if (val_metrics["group"] == "year").any():
        raise ValueError("val_metrics có nhóm 'year', có thể đã truyền nhầm bảng của test.")
    val = _get_metric(val_metrics, "overall")
    config_json = _to_json(config)

    row = dict.fromkeys(cfg.RESULT_COLS)
    if test_metrics is not None:
        _check_models_final(model, cfg)
        if config_json != _to_json(cfg.FINAL_MODELS.get(model, {})):
            raise LockedTestError(f"Cấu hình của {model} khác cấu hình đã chốt trong FINAL_MODELS.")
        test, year = _get_metric(test_metrics, "overall"), _get_metric(test_metrics, "year")
        row.update({f"test_{name}": test[name] for name in METRICS})
        row["test_mape_2017"] = year["mape"]

    row.update({f"val_{name}": val[name] for name in METRICS})
    row.update(
        run_time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        git_commit=get_git_commit(cfg),
        model=model,
        config=config_json,
        loss=loss,
        seed=seed,
        n_configs=n_configs,
        train_seconds=train_seconds,
        hardware=hardware,
    )

    path = Path(results_dir or cfg.RESULTS_DIR) / f"{model}.csv"
    is_new = not path.exists()
    prefix = b""
    if not is_new:
        _read_result_rows(path, cfg)               # báo lỗi trước khi ghi nếu header sai
        if not path.read_bytes().endswith(b"\n"):  # tránh nối vào cuối dòng cũ
            prefix = b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = pd.DataFrame([row], columns=cfg.RESULT_COLS).to_csv(
        index=False, header=is_new, lineterminator="\n"
    )
    with path.open("ab") as file:
        file.write(prefix + line.encode("utf-8"))
    return row


def load_all_results(results_dir: Path | None = None, cfg=settings) -> pd.DataFrame:
    """Gộp các file results/<model>.csv thành một bảng để làm báo cáo (không ghi file)."""
    results_dir = Path(results_dir or cfg.RESULTS_DIR)
    text = ",".join(cfg.RESULT_COLS) + "\n"
    for model in cfg.MODEL_NAMES:
        path = results_dir / f"{model}.csv"
        if not path.exists():
            continue
        rows = _read_result_rows(path, cfg)
        names = pd.read_csv(io.StringIO(",".join(cfg.RESULT_COLS) + "\n" + rows))["model"]
        if not (names == model).all():
            raise ValueError(f"{path.name} có dòng không phải của model {model}.")
        text += rows
    return pd.read_csv(io.StringIO(text), float_precision="round_trip")


# ------------------------------------------------------- Chạy test chính thức
def require_commit(cfg=settings) -> str:
    """Trả về commit hiện tại; báo lỗi nếu code chưa commit hoặc không đọc được commit."""
    commit = get_git_commit(cfg)
    if commit == "unknown" or commit.endswith("-dirty"):
        raise LockedTestError(f"Phải commit code trước khi chạy test (commit hiện tại: {commit}).")
    return commit


def get_test_metrics_path(model: str, cfg=settings) -> Path:
    """Đường dẫn file metric đầy đủ trên test của một model."""
    _check_model(model, cfg)
    return Path(cfg.RESULTS_DIR) / cfg.TEST_METRICS_FILE.format(model=model)


def _count_test_rows(model: str, cfg) -> int:
    """Số dòng đã có metric test trong results/<model>.csv."""
    path = Path(cfg.RESULTS_DIR) / f"{model}.csv"
    if not path.exists():
        return 0
    text = ",".join(cfg.RESULT_COLS) + "\n" + _read_result_rows(path, cfg)
    return int(pd.read_csv(io.StringIO(text))["test_mape"].notna().sum())


def require_first_test_run(model: str, n_seeds: int, cfg=settings) -> str:
    """Kiểm tra trước khi chạy test chính thức (mục 4.5, bản 27); trả về commit hiện tại.

    1. Cổng test đã mở cho `model` (FINAL_MODELS có đủ các model cần thiết).
    2. Code đã commit.
    3. Chưa chạy test: results/<model>.csv có đúng `len(lý do chạy lại) × n_seeds` dòng có metric
       test. Lần đầu (chưa có lý do) thì với model khác naive còn phải chưa có file dự báo test
       và file metric test. Naive đã có file dự báo test từ trước nên chỉ kiểm tra theo results.
    """
    _check_test_unlocked(model, True, cfg)
    commit = require_commit(cfg)
    reasons = list(cfg.TEST_RERUN_REASONS.get(model, []))
    if not all(isinstance(reason, str) and reason.strip() for reason in reasons):
        raise ValueError(f"TEST_RERUN_REASONS[{model!r}] có lý do rỗng.")
    done, allowed = _count_test_rows(model, cfg), len(reasons) * n_seeds
    if done != allowed:
        raise LockedTestError(
            f"results/{model}.csv đã có {done} dòng kết quả test, cần đúng {allowed} để chạy lần này "
            f"({len(reasons)} lý do chạy lại × {n_seeds} seed). Test chỉ chạy một lần; muốn chạy lại "
            "thì sửa docs, thêm lý do vào TEST_RERUN_REASONS và commit trước (mục 4.5)."
        )
    if not reasons and model != "naive":
        found = sorted(path.name for path in Path(cfg.PREDICTIONS_DIR).glob(f"{model}_test*.csv"))
        if get_test_metrics_path(model, cfg).exists():
            found.append(get_test_metrics_path(model, cfg).name)
        if found:
            raise LockedTestError(
                f"Đã có file của lần chạy test trước: {found}. Test chỉ chạy một lần (mục 4.5)."
            )
    return commit


def save_test_metrics(
    model: str, tables: dict[int | None, pd.DataFrame], commit: str, cfg=settings
) -> Path:
    """Ghi bảng metric đầy đủ trên test (mỗi seed một khối) vào results/<model>_test_metrics.csv.

    `tables` là {seed: bảng của `evaluate` trên test}; naive dùng seed None.
    """
    blocks = []
    run_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for seed, table in tables.items():
        if not (table["group"] == "year").any():
            raise ValueError("Bảng metric không có nhóm 'year', có thể không phải bảng của test.")
        info = {"run_time": run_time, "git_commit": commit, "model": model, "seed": seed}
        blocks.append(table.assign(**info)[TEST_METRICS_COLS])
    data = pd.concat(blocks, ignore_index=True).astype({"seed": "Int64"})
    path = get_test_metrics_path(model, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(data.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    os.replace(tmp_path, path)
    return path
