"""Cấu hình cuối của model C (LSTM): python entrypoint/run_lstm_final.py <check|test> [--best-dir DIR]

Lệnh (mục 4.5 của docs: cách C dự báo test khai báo ở bản 26, cách chạy test ở bản 27):
  check  Kiểm tra trọng số đã lưu của 3 seed trước khi dự báo test. CHỈ dùng val:
         - SHA-256 của file sạch khớp giá trị lúc train.
         - best/config.json giống hệt cột config của 3 dòng (seed 42, 43, 44) trong results/lstm.csv.
         - Scaler fit lại trên train khớp best/scaler.json.
         - Với từng seed: nạp model_seed<k>.keras, dự báo val, so với best/pred_val_seed<k>.csv và
           predictions/lstm_val_seed<k>.csv (lệch tối đa RELOAD_TOL_MW = 0,01 MW), và MAPE của
           file dự báo đã lưu khớp val_mape trong results/lstm.csv.
         Không ghi file, không gọi log_result, không đọc test. Mã thoát 1 nếu có mục không đạt.
  test   Test chính thức, chỉ chạy một lần (require_first_test_run):
         - FINAL_MODELS["lstm"] phải giống best/config.json; cổng test đã mở; code đã commit.
         - Chạy check; không đạt thì dừng, chưa tạo cửa sổ test.
         - Dự báo test bằng trọng số đã lưu của 3 seed (KHÔNG train lại, chạy trên CPU).
         - Ghi predictions/lstm_test_seed<k>.csv, 1 dòng log_result có cột test mỗi seed (val tính
           trên dự báo val của model nạp lại; train_seconds và hardware chép từ dòng tune của seed
           đó) và results/lstm_test_metrics.csv. Chỉ ghi khi mọi seed đã tính xong.
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

# Cho phép import config và src khi chạy script từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import settings  # noqa: E402

MODEL = "lstm"
COMMANDS = ("check", "test")
# SHA-256 của PJME_clean.csv lúc train C (ghi trong notebook của Hồng Bảo)
CLEAN_SHA256 = "ac7ca17a65038ebb4d84daff4a8582bfbe288b61c2c975b1c25448899d6ad54f"
DEFAULT_BEST_DIR = settings.OUTPUT_ROOT / "experiments" / "lstm_grid36" / "best"
RELOAD_TOL_MW = 0.01        # giống RELOAD_TOL_MW của lstm_tuning, không nới
SCALER_RTOL = 1e-12         # scaler fit lại trên cùng dữ liệu phải ra cùng số
MAPE_TOL = 1e-9             # MAPE của file đã lưu so với results/lstm.csv (điểm phần trăm)
TEST_COLS = ("test_mape", "test_mae", "test_rmse", "test_mape_2017")


class CheckResult(NamedTuple):
    """Kết quả lệnh check."""

    ok: bool
    info: dict
    table: pd.DataFrame                     # theo seed
    val_preds: dict[int, pd.DataFrame]      # dự báo val của model nạp lại, theo seed


class CheckFailed(RuntimeError):
    """Lệnh check không đạt nên không được dự báo test."""


# ------------------------------------------------------------- Các bước kiểm tra
def config_json(config: dict) -> str:
    """Cấu hình dạng JSON, cùng cách ghi với cột config của results (key theo thứ tự)."""
    return json.dumps(config, sort_keys=True, ensure_ascii=False)


def final_rows(results: pd.DataFrame, config: dict, cfg=settings) -> pd.DataFrame:
    """Các dòng của cấu hình cuối trong results/lstm.csv, đúng 1 dòng cho mỗi seed của FINAL_SEEDS.

    Chỉ lấy dòng tune (các cột test để trống); dòng của lần chạy test bị bỏ qua.
    Báo lỗi nếu thiếu seed hoặc có seed lặp.
    """
    rows = results[(results["model"] == MODEL) & (results["config"] == config_json(config))]
    rows = rows[rows[list(TEST_COLS)].isna().all(axis=1)]
    seeds = sorted(rows["seed"].astype(int))
    if seeds != sorted(cfg.FINAL_SEEDS):
        raise ValueError(
            f"Cần đúng 1 dòng cho mỗi seed {list(cfg.FINAL_SEEDS)} của cấu hình trong config.json, "
            f"nhưng results có seed {seeds}."
        )
    return rows.set_index(rows["seed"].astype(int)).sort_index()


def scaler_gaps(scaler, saved: dict) -> dict:
    """Chênh lệch tương đối giữa scaler fit lại và scaler.json."""
    fitted = {"mean": float(scaler.mean_[0]), "scale": float(scaler.scale_[0])}
    return {key: abs(fitted[key] - saved[key]) / abs(saved[key]) for key in ("mean", "scale")}


def prediction_gap(new: pd.DataFrame, ref: pd.DataFrame, cfg=settings) -> float:
    """Lệch tối đa (MW) của y_pred. Báo lỗi nếu khác giờ hoặc khác y_true."""
    time_col, true_col, pred_col = cfg.PRED_COLS
    if len(new) != len(ref) or not (new[time_col].to_numpy() == ref[time_col].to_numpy()).all():
        raise ValueError("Hai bảng dự báo không cùng các giờ.")
    if not np.allclose(new[true_col].to_numpy(), ref[true_col].to_numpy(), rtol=0, atol=1e-9):
        raise ValueError("Hai bảng dự báo có y_true khác nhau.")
    return float(np.abs(new[pred_col].to_numpy() - ref[pred_col].to_numpy()).max())


def check_seed(
    pred: pd.DataFrame,
    refs: dict[str, pd.DataFrame],
    result_mape: float,
    score: Callable[[pd.DataFrame], float],
    cfg=settings,
) -> dict:
    """So dự báo val của model nạp lại với các file đã lưu, và MAPE của file đã lưu với results.

    `refs` đặt file dự báo của `best/` ở key đầu tiên; MAPE được tính trên file này.
    """
    row = {f"gap_{name}": prediction_gap(pred, ref, cfg) for name, ref in refs.items()}
    saved_mape = score(next(iter(refs.values())))
    row |= {
        "mape_results": result_mape,
        "mape_saved": saved_mape,
        "mape_reloaded": score(pred),
    }
    row["ok"] = bool(
        all(row[f"gap_{name}"] <= RELOAD_TOL_MW for name in refs)
        and abs(saved_mape - result_mape) <= MAPE_TOL
    )
    return row


# ---------------------------------------------------------------- Lệnh check
def run_check(
    best_dir: Path,
    clean_sha256: str,
    results: pd.DataFrame,
    predict_val: Callable[[dict, int], pd.DataFrame],
    scaler,
    load_preds: Callable[[Path], pd.DataFrame],
    score: Callable[[pd.DataFrame], float],
    cfg=settings,
) -> CheckResult:
    """Chạy mọi bước kiểm tra, chỉ dùng val. Không ghi file.

    `predict_val(config, seed)` nạp model_seed<k>.keras và trả về bảng dự báo val (MW).
    `scaler` là scaler fit lại trên train, được so với best/scaler.json.
    """
    best_dir = Path(best_dir)
    saved = json.loads((best_dir / "config.json").read_text(encoding="utf-8"))
    config = saved["config"]
    rows = final_rows(results, config, cfg)

    gaps = scaler_gaps(scaler, json.loads((best_dir / "scaler.json").read_text(encoding="utf-8")))
    info = {
        "config_no": saved["config_no"],
        "clean_sha256": clean_sha256,
        "clean_ok": clean_sha256 == CLEAN_SHA256,
        "config_ok": True,                       # final_rows đã báo lỗi nếu không khớp
        "scaler_gaps": gaps,
        "scaler_ok": all(gap <= SCALER_RTOL for gap in gaps.values()),
    }

    table, val_preds = [], {}
    for seed in cfg.FINAL_SEEDS:
        refs = {
            "best": load_preds(best_dir / f"pred_val_seed{seed}.csv"),
            "predictions": load_preds(cfg.PREDICTIONS_DIR / f"{MODEL}_val_seed{seed}.csv"),
        }
        val_preds[seed] = predict_val(config, seed)
        result_mape = float(rows.loc[seed, "val_mape"])
        table.append({"seed": seed} | check_seed(val_preds[seed], refs, result_mape, score, cfg))
    table = pd.DataFrame(table)

    ok = info["clean_ok"] and info["scaler_ok"] and bool(table["ok"].all())
    return CheckResult(ok, info, table, val_preds)


# ----------------------------------------------------------------- Lệnh test
def run_test(
    best_dir: Path,
    results: pd.DataFrame,
    clean: pd.DataFrame,
    check: Callable[[], CheckResult],
    predict_test: Callable[[dict, int], pd.DataFrame],
    cfg=settings,
) -> pd.DataFrame:
    """Test chính thức của C (mục 4.5, bản 27); trả về bảng theo seed.

    `check()` chạy lệnh check; `predict_test(config, seed)` nạp model_seed<k>.keras và trả về
    bảng dự báo test (MW). `predict_test` chỉ được gọi sau khi check đạt.
    """
    from src.evaluate import (
        evaluate, log_result, require_commit, require_first_test_run, save_predictions,
        save_test_metrics,
    )

    saved = json.loads((Path(best_dir) / "config.json").read_text(encoding="utf-8"))
    locked = cfg.FINAL_MODELS.get(MODEL)
    if locked is None or config_json(locked) != config_json(saved["config"]):
        raise ValueError('FINAL_MODELS["lstm"] chưa có hoặc khác best/config.json.')
    require_first_test_run(MODEL, len(cfg.FINAL_SEEDS), cfg)
    result = check()
    if not result.ok:
        raise CheckFailed("Lệnh check không đạt nên không dự báo test.")

    rows = final_rows(results, locked, cfg)
    n_configs = int(results.loc[results["model"] == MODEL, "config"].nunique())
    outputs = []
    for seed in cfg.FINAL_SEEDS:
        pred = predict_test(locked, seed)
        test_metrics = evaluate(pred, "test", clean, cfg, model=MODEL, allow_test=True)
        val_metrics = evaluate(result.val_preds[seed], "val", clean, cfg)
        outputs.append((seed, pred, val_metrics, test_metrics))

    # Chỉ ghi khi mọi seed đã tính xong, và code không bị sửa trong lúc chạy
    commit = require_commit(cfg)
    table = []
    for seed, pred, val_metrics, test_metrics in outputs:
        save_predictions(pred, MODEL, "test", clean, seed=seed, cfg=cfg)
        row = log_result(
            MODEL, locked, val_metrics, loss=locked["loss"], seed=seed, n_configs=n_configs,
            train_seconds=float(rows.loc[seed, "train_seconds"]),
            hardware=str(rows.loc[seed, "hardware"]),
            test_metrics=test_metrics, cfg=cfg,
        )
        table.append({"seed": seed, "val_mape": row["val_mape"]} | {name: row[name] for name in TEST_COLS})
    save_test_metrics(MODEL, {seed: metrics for seed, _, _, metrics in outputs}, commit, cfg)
    return pd.DataFrame(table)


def make_predictor(best_dir: Path, clean: pd.DataFrame, scaler):
    """Hàm dự báo từ trọng số đã lưu (cần Keras): predict(config, seed, split).

    Cửa sổ của một tập chỉ được tạo ở lần gọi đầu tiên với tập đó, nên lệnh check không tạo
    cửa sổ test, và lệnh test chỉ tạo khi check đã đạt.
    """
    import keras

    from src.make_samples import get_target_days, make_windows, to_predictions
    from src.pipelines.lstm_pipeline import build_data, calendar_table, check_data, predict_mw

    days = get_target_days(clean).days
    features = calendar_table(clean)
    windows = {}

    def predict(config: dict, seed: int, split: str) -> pd.DataFrame:
        if split not in windows:
            windows[split] = make_windows(clean, days[split])
        data = build_data(windows[split], scaler, features, config["seq_cols"], config["day_cols"])
        check_data(data, split)
        keras.backend.clear_session()
        model = keras.models.load_model(Path(best_dir) / f"model_seed{seed}.keras")
        return to_predictions(data.target_index, predict_mw(model, data, scaler), clean)

    return predict


def print_report(result: CheckResult, best_dir: Path) -> None:
    """In kết quả kiểm tra."""
    ok, info, table = result.ok, result.info, result.table
    print(f"Thư mục trọng số: {best_dir}")
    print(f"Cấu hình cuối: #{info['config_no']} (config.json khớp 3 dòng của results/lstm.csv)")
    print(f"SHA-256 file sạch: {info['clean_sha256']} ({'khớp' if info['clean_ok'] else 'KHÔNG KHỚP'})")
    gaps = ", ".join(f"{key} {gap:.2e}" for key, gap in info["scaler_gaps"].items())
    print(f"Scaler fit lại so với scaler.json (lệch tương đối): {gaps} ({'khớp' if info['scaler_ok'] else 'KHÔNG KHỚP'})")
    print(f"\nTheo seed (gap: lệch tối đa của y_pred, MW, ngưỡng {RELOAD_TOL_MW}; MAPE trên VAL, %):")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.6f}".format):
        print(table.to_string(index=False))
    mapes = table["mape_reloaded"]
    print(f"\nMAPE val của model nạp lại: {mapes.mean():.4f} ± {mapes.std(ddof=1):.4f} (mean ± std, ddof=1)")
    print("Kết quả: ĐẠT" if ok else "Kết quả: KHÔNG ĐẠT")
    print("Bước check: không ghi file, không ghi results, không dùng test.")


def prepare(best_dir: Path):
    """Đọc dữ liệu thật; trả về (clean, results, predict, hàm chạy check có in kết quả)."""
    from src.evaluate import evaluate, load_all_results, load_predictions
    from src.pipelines.lstm_pipeline import fit_load_scaler
    from src.preprocess import file_sha256, load_clean

    clean = load_clean()
    scaler = fit_load_scaler(clean)
    results = load_all_results()
    predict = make_predictor(best_dir, clean, scaler)

    def score(pred: pd.DataFrame) -> float:
        metrics = evaluate(pred, "val", clean)
        return float(metrics.loc[metrics["group"] == "overall", "mape"].iloc[0])

    def run_and_print_check() -> CheckResult:
        result = run_check(
            best_dir=best_dir,
            clean_sha256=file_sha256(settings.CLEAN_CSV),
            results=results,
            predict_val=lambda config, seed: predict(config, seed, "val"),
            scaler=scaler,
            load_preds=load_predictions,
            score=score,
        )
        print_report(result, best_dir)
        return result

    return clean, results, predict, run_and_print_check


def check(best_dir: Path) -> bool:
    """Lệnh check trên dữ liệu thật."""
    return prepare(best_dir)[3]().ok


def test(best_dir: Path) -> bool:
    """Lệnh test trên dữ liệu thật (test chính thức, chỉ chạy một lần)."""
    clean, results, predict, run_and_print_check = prepare(best_dir)
    table = run_test(
        best_dir, results, clean, run_and_print_check,
        lambda config, seed: predict(config, seed, "test"),
    )
    print("\nTest chính thức của C (trọng số đã lưu, không train lại; mape: %):")
    print(table.round(4).to_string(index=False))
    for name in ("test_mape", "test_mape_2017"):
        print(f"{name}: {table[name].mean():.4f} ± {table[name].std(ddof=1):.4f} (mean ± std, ddof=1)")
    return True


def main(argv: list[str] | None = None) -> int:
    """Đọc lệnh và chạy. Trả về mã thoát: 0 nếu đạt, 1 nếu không."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Cấu hình cuối của model C; chỉ lệnh test dùng tập test.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--best-dir", type=Path, default=DEFAULT_BEST_DIR)
    args = parser.parse_args(argv)
    command = check if args.command == "check" else test
    try:
        ok = command(args.best_dir)
    except (ValueError, FileNotFoundError, RuntimeError) as error:   # gồm LockedTestError, CheckFailed
        print(f"Kết quả: KHÔNG ĐẠT ({error})")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
