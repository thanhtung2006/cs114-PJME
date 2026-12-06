"""Quy trình thực nghiệm của model A: ablation, tune, chọn cấu hình cuối, ghi kết quả.

Luật và thứ tự: mục 4.5 và 5A của docs. Module chỉ dùng train và val, không dùng test.
Không import xgboost: hàm train (`fit`) và hàm tính importance được truyền vào, nên test
luồng chạy không cần train thật.

Mỗi bước gọi lại các bước trước với `train=False`, tức là chỉ đọc kết quả đã ghi và kiểm tra
lại quyết định. Nếu bước trước chưa chạy thì báo lỗi.
"""

import csv
import io
import json
import os
import platform
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from config import settings
from config import xgb_settings
from src.evaluate import (
    check_predictions,
    evaluate,
    get_git_commit,
    log_result,
    save_predictions,
)
from src.make_samples import get_target_days, make_windows, to_predictions

KEEP, DROP = "keep", "drop"
NO_OBSERVED = "none"
NO_OBSERVED_REASON = "Không dùng cấu hình dành cho thay đổi do quan sát, chuyển sang tune."


class StepError(RuntimeError):
    """Chạy sai thứ tự, hoặc kết quả đã ghi không khớp với quy trình."""


class BudgetError(RuntimeError):
    """Đã dùng hết ngân sách cấu hình."""


class Run(NamedTuple):
    """Một lần chạy đã ghi trong xgb_runs.csv."""

    config_no: int
    stage: str
    change: str
    compared_with: int | None
    trial: dict
    seed: int
    mape: float                    # overall MAPE trên val, chưa làm tròn
    special: float                 # MAPE của nhóm special_days trên val
    best_iteration: int
    hit_cap: bool
    decision: str                  # "keep", "drop", hoặc "" nếu bước này không có luật


# ------------------------------------------------------------ Cấu hình và luật
def trial_key(trial: dict) -> str:
    """JSON có thứ tự key cố định, giống cột config của log_result."""
    return json.dumps(trial, sort_keys=True, ensure_ascii=False)


def baseline_trial(xcfg=xgb_settings) -> dict:
    """Cấu hình mốc: bộ 5A, target y, tham số cố định."""
    return {"features": list(xcfg.BASE_FEATURES), "target": xcfg.TARGET_Y, **xcfg.BASE_PARAMS}


def apply_change(trial: dict, change: dict, xcfg=xgb_settings) -> dict:
    """Áp dụng một thay đổi: chỉ đổi target, chỉ thêm hoặc chỉ bỏ feature."""
    kinds = [kind for kind in ("target", "add", "remove") if kind in change]
    if len(kinds) != 1:
        raise ValueError(f"Mỗi thay đổi phải có đúng một trong target, add, remove: {change}.")
    if kinds == ["target"]:
        if change["target"] not in xcfg.TARGETS or change["target"] == trial["target"]:
            raise ValueError(f"Không đổi được target sang {change['target']!r}.")
        return {**trial, "target": change["target"]}

    order = [name for group in xcfg.FEATURE_GROUPS.values() for name in group]
    names, current = list(change[kinds[0]]), set(trial["features"])
    if not names or len(set(names)) != len(names) or not set(names) <= set(order):
        raise ValueError(f"Danh sách feature rỗng, bị trùng hoặc có tên không hợp lệ: {names}.")
    if kinds == ["add"]:
        if current & set(names):
            raise ValueError(f"Feature đã có trong cấu hình: {sorted(current & set(names))}.")
        selected = current | set(names)
    else:
        if not set(names) <= current:
            raise ValueError(f"Feature không có trong cấu hình: {sorted(set(names) - current)}.")
        selected = current - set(names)
    return {**trial, "features": [name for name in order if name in selected]}


def describe_change(change: dict) -> str:
    """Mô tả ngắn của một thay đổi, dùng cho cột change."""
    if "target" in change:
        return f"target: {change['target']}"
    kind = "add" if "add" in change else "remove"
    return f"{kind}: {', '.join(change[kind])}"


def decide(
    rule: str,
    old: tuple[float, float],
    new: tuple[float, float],
    xcfg=xgb_settings,
) -> str:
    """Trả về "keep" hoặc "drop"; `old` và `new` là (overall MAPE, special_days MAPE)."""
    (old_mape, old_special), (new_mape, new_special) = old, new
    if not np.isfinite([old_mape, old_special, new_mape, new_special]).all():
        raise ValueError("MAPE phải là số hữu hạn.")
    if rule == xcfg.RULE_IMPROVE:
        keep = old_mape - new_mape >= xcfg.MAPE_THRESHOLD - xcfg.MAPE_TOL
    elif rule == xcfg.RULE_NOT_WORSE:
        keep = new_mape - old_mape <= xcfg.MAPE_THRESHOLD + xcfg.MAPE_TOL
    elif rule == xcfg.RULE_FLAGS:          # không dùng ngưỡng hay sai số
        keep = new_mape <= old_mape and new_special < old_special
    else:
        raise ValueError(f"Không có luật {rule!r}.")
    return KEEP if keep else DROP


def hardware_name(trial: dict) -> str:
    """Mô tả phần cứng ghi vào cột hardware: CPU và số luồng của xgboost."""
    return f"CPU {platform.processor()}, {trial['nthread']} luồng"


def is_sampled(trial: dict) -> bool:
    """True nếu cấu hình có lấy mẫu, tức là kết quả phụ thuộc vào seed."""
    return trial["subsample"] < 1 or trial["colsample_bytree"] < 1


# ------------------------------------------------------------- Đọc và ghi file
def _read_rows(path: Path, columns: list[str]) -> list[dict]:
    """Đọc mọi dòng của một file CSV dưới dạng chuỗi; trả về [] nếu chưa có file."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != columns:
            raise ValueError(f"Header của {path.name} không khớp config.")
        return list(reader)


def _append_rows(path: Path, columns: list[str], rows: list[dict]) -> None:
    """Thêm các dòng vào cuối file trong một lần ghi, không sửa dòng cũ."""
    _read_rows(path, columns)                      # báo lỗi trước khi ghi nếu header sai
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    if not path.exists():
        writer.writeheader()
    elif not path.read_bytes().endswith(b"\n"):    # tránh nối vào cuối dòng cũ
        buffer.write("\n")
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as file:
        file.write(buffer.getvalue().encode("utf-8"))


def _write_table(table: pd.DataFrame, path: Path) -> None:
    """Ghi cả bảng, thay file cũ nếu có; ghi ra file tạm trước để không làm hỏng file cũ."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    os.replace(tmp_path, path)


def _group_mape(metrics: pd.DataFrame, group: str) -> float:
    """MAPE của nhóm chỉ có một dòng trong bảng của `evaluate`."""
    values = metrics.loc[metrics["group"] == group, "mape"]
    if len(values) != 1:
        raise ValueError(f"Bảng metric cần đúng 1 dòng '{group}', hiện có {len(values)}.")
    return float(values.iloc[0])


# ---------------------------------------------------------- Chạy một cấu hình
class Runner:
    """Giữ dữ liệu train, val và chạy từng cấu hình.

    `fit(trial, train, val, seed)` trả về đối tượng có y_pred (MW), best_iteration, hit_cap
    và train_seconds, ví dụ `xgboost_model.fit_model`.
    """

    def __init__(self, clean: pd.DataFrame, fit: Callable, cfg=settings, xcfg=xgb_settings):
        reasons = xcfg.RERUN_REASONS
        if set(reasons) != set(range(2, xcfg.RUN_VERSION + 1)) or not all(reasons.values()):
            raise ValueError("RERUN_REASONS phải có lý do cho mọi RUN_VERSION từ 2 trở đi.")
        self.clean, self.fit, self.cfg, self.xcfg = clean, fit, cfg, xcfg
        days = get_target_days(clean, cfg).days    # không tạo cửa sổ cho test
        self.train = make_windows(clean, days["train"])
        self.val = make_windows(clean, days["val"])
        self.runs_path = Path(cfg.RESULTS_DIR) / xcfg.RUNS_FILE
        self.results_path = Path(cfg.RESULTS_DIR) / f"{xcfg.MODEL}.csv"

    def require_commit(self) -> str:
        """Trả về commit hiện tại; báo lỗi nếu code chưa commit."""
        commit = get_git_commit(self.cfg)
        if commit == "unknown" or commit.endswith("-dirty"):
            raise StepError(f"Phải commit code trước khi chạy (commit hiện tại: {commit}).")
        return commit

    def rows(self, kind: str) -> list[dict]:
        """Các dòng thuộc loại `kind` của phiên bản chạy hiện tại trong xgb_runs.csv."""
        rows = _read_rows(self.runs_path, self.xcfg.RUN_COLS)
        version = str(self.xcfg.RUN_VERSION)
        return [row for row in rows if row["kind"] == kind and row["run_version"] == version]

    def append(self, kind: str, rows: list[dict], commit: str) -> None:
        """Thêm các dòng vào xgb_runs.csv, kèm thời điểm, commit và phiên bản chạy."""
        common = {
            "run_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": commit,
            "run_version": self.xcfg.RUN_VERSION,
            "kind": kind,
        }
        _append_rows(self.runs_path, self.xcfg.RUN_COLS, [common | row for row in rows])

    def runs(self) -> list[Run]:
        """Mọi lần chạy của phiên bản hiện tại, theo thứ tự đã ghi."""
        return [
            Run(
                config_no=int(row["config_no"]),
                stage=row["stage"],
                change=row["change"],
                compared_with=int(row["compared_with"]) if row["compared_with"] else None,
                trial=json.loads(row["config"]),
                seed=int(row["seed"]),
                mape=float(row["val_mape"]),
                special=float(row["val_special_mape"]),
                best_iteration=int(row["best_iteration"]),
                hit_cap=row["hit_cap"] == "1",
                decision=row["decision"],
            )
            for row in self.rows("run")
        ]

    def tried_configs(self) -> list[str]:
        """Các cấu hình khác nhau đã thử ở MỌI phiên bản chạy, theo thứ tự thử lần đầu."""
        rows = _read_rows(self.results_path, self.cfg.RESULT_COLS)
        return list(dict.fromkeys(row["config"] for row in rows))

    def score_val(self, y_pred: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Kiểm tra dự báo val (MW), trả về (bảng dự báo, bảng metric)."""
        pred = to_predictions(self.val.target_index, y_pred, self.clean)
        check_predictions(pred, "val", self.clean, self.cfg)
        return pred, evaluate(pred, "val", self.clean, self.cfg)

    def run(
        self,
        trial: dict,
        *,
        stage: str,
        change: str,
        seed: int | None = None,
        compared_with: Run | None = None,
        rule: str | None = None,
        train: bool = True,
    ) -> Run:
        """Chạy và ghi một cấu hình; nếu đã có kết quả thì dùng lại, không train lại."""
        seed = self.cfg.SEED if seed is None else seed
        base_no = compared_with.config_no if compared_with else None
        found = self._find(trial, seed)
        if found is None:
            if not train:
                raise StepError(f"Chưa có kết quả của bước '{stage}' ({change}), hãy chạy bước đó trước.")
            found = self._execute(trial, stage, change, seed, compared_with, rule)

        decision = self._decide(rule, compared_with, found.mape, found.special)
        expected = (stage, change, base_no, decision)
        recorded = (found.stage, found.change, found.compared_with, found.decision)
        if recorded != expected:
            raise StepError(
                f"Cấu hình #{found.config_no} đã ghi {recorded}, nhưng bước này cần {expected}. "
                "Một cấu hình không được thử ở hai bước. Nếu do sửa lỗi code thì tăng RUN_VERSION."
            )
        return found

    def _find(self, trial: dict, seed: int) -> Run | None:
        """Lần chạy mới nhất của cặp (cấu hình, seed) trong phiên bản hiện tại."""
        key = trial_key(trial)
        found = [run for run in self.runs() if run.seed == seed and trial_key(run.trial) == key]
        return found[-1] if found else None

    def _decide(self, rule: str | None, old: Run | None, mape: float, special: float) -> str:
        """Áp luật so với cấu hình đang giữ; bước không có luật thì trả về chuỗi rỗng."""
        if rule is None:
            return ""
        return decide(rule, (old.mape, old.special), (mape, special), self.xcfg)

    def _execute(
        self, trial: dict, stage: str, change: str, seed: int, old: Run | None, rule: str | None
    ) -> Run:
        """Train, đánh giá trên val rồi ghi vào cả hai file kết quả."""
        tried, key = self.tried_configs(), trial_key(trial)
        if key not in tried:
            tried.append(key)
        if len(tried) > self.xcfg.MAX_CONFIGS:
            raise BudgetError(f"Đã dùng hết ngân sách {self.xcfg.MAX_CONFIGS} cấu hình.")
        config_no = tried.index(key) + 1

        self.require_commit()
        fit = self.fit(trial, self.train, self.val, seed)
        _, metrics = self.score_val(fit.y_pred)
        mape, special = _group_mape(metrics, "overall"), _group_mape(metrics, "special_days")
        decision = self._decide(rule, old, mape, special)
        # Code có thể bị sửa trong lúc train. Chỉ kiểm tra trước khi ghi, để ghi đủ cả hai file
        commit = self.require_commit()

        log_result(
            self.xcfg.MODEL,
            trial,
            metrics,
            loss=trial["loss"],
            seed=seed,
            n_configs=len(tried),
            train_seconds=fit.train_seconds,
            hardware=hardware_name(trial),
            cfg=self.cfg,
        )
        row = {
            "config_no": config_no,
            "stage": stage,
            "change": change,
            "compared_with": old.config_no if old else "",
            "config": key,
            "seed": seed,
            "val_mape": repr(mape),                # giữ đủ chữ số để kiểm tra lại quyết định
            "val_special_mape": repr(special),
            "best_iteration": fit.best_iteration,
            "hit_cap": int(fit.hit_cap),
            "decision": decision,
            "reason": self.xcfg.RERUN_REASONS.get(self.xcfg.RUN_VERSION, ""),
        }
        self.append("run", [row], commit)
        return self._find(trial, seed)

    def refit(self, run: Run, **fit_options):
        """Train lại một cấu hình đã ghi (không thêm dòng); báo lỗi nếu MAPE không khớp.

        `fit_options` được truyền thêm cho hàm train, ví dụ `history`.
        """
        self.require_commit()
        fit = self.fit(run.trial, self.train, self.val, run.seed, **fit_options)
        pred, metrics = self.score_val(fit.y_pred)
        mape = _group_mape(metrics, "overall")
        if abs(mape - run.mape) > self.xcfg.REFIT_MAPE_TOL:
            raise StepError(
                f"Train lại #{run.config_no} (seed {run.seed}) ra MAPE {mape!r}, "
                f"khác giá trị đã ghi {run.mape!r}."
            )
        return fit, pred, metrics


def runs_table(runner: Runner) -> pd.DataFrame:
    """Bảng các lần chạy của phiên bản hiện tại, dùng để in."""
    columns = [
        "config_no", "stage", "change", "compared_with", "seed", "mape", "special",
        "best_iteration", "hit_cap", "decision",
    ]
    rows = [[getattr(run, name) for name in columns] for run in runner.runs()]
    table = pd.DataFrame(rows, columns=columns)
    return table.astype({"compared_with": "Int64"})


# ---------------------------------------------------------------- Các bước chạy
def run_baseline(runner: Runner, train: bool = True) -> Run:
    """Cấu hình #1: mốc 5A."""
    return runner.run(baseline_trial(runner.xcfg), stage="baseline", change="5A", train=train)


def _run_cumulative(
    runner: Runner, held: Run, steps: list[dict], stage: str, train: bool
) -> Run:
    """Chạy cộng dồn: mỗi bước so với cấu hình đang giữ. Trả về cấu hình đang giữ sau cùng."""
    for number, step in enumerate(steps, start=1):
        result = runner.run(
            apply_change(held.trial, step, runner.xcfg),
            stage=f"{stage}_{number}",
            change=describe_change(step),
            compared_with=held,
            rule=step["rule"],
            train=train,
        )
        if result.decision == KEEP:
            held = result
    return held


def run_ablation(runner: Runner, train: bool = True) -> Run:
    """Cấu hình #2–5. Trả về cấu hình đang giữ sau ablation."""
    held = run_baseline(runner, train=False)
    return _run_cumulative(runner, held, list(runner.xcfg.ABLATION_STEPS), "ablation", train)


def make_val_report(runner: Runner) -> tuple[Run, pd.DataFrame]:
    """Lưu và trả về bảng sai số trên val của cấu hình đang giữ sau ablation."""
    held = run_ablation(runner, train=False)
    _, _, metrics = runner.refit(held)
    report = metrics[metrics["group"].isin(runner.xcfg.VAL_ERROR_GROUPS)].reset_index(drop=True)
    table = report.copy()
    table.insert(0, "config_no", held.config_no)
    table.insert(0, "run_version", runner.xcfg.RUN_VERSION)
    table.insert(0, "git_commit", runner.require_commit())
    _write_table(table, Path(runner.cfg.RESULTS_DIR) / runner.xcfg.VAL_ERRORS_FILE)
    return held, report


def _observed_steps(runner: Runner) -> list[dict]:
    """Kiểm tra OBSERVED_CHANGES và gắn luật cho từng thay đổi.

    Mỗi thay đổi phải là đúng một ứng viên. Ablation không dùng feature ứng viên, nên mọi
    thay đổi đều hợp lệ và luôn tạo ra cấu hình mới.
    """
    xcfg, changes = runner.xcfg, runner.xcfg.OBSERVED_CHANGES
    if changes is None:
        raise StepError("Chưa quyết định OBSERVED_CHANGES trong config/xgb_settings.py.")
    if len(changes) > xcfg.MAX_OBSERVED_CHANGES:
        raise ValueError(f"Tối đa {xcfg.MAX_OBSERVED_CHANGES} thay đổi do quan sát.")

    for change in changes:
        if set(change) != {"add", "reason"} or not change["reason"].strip():
            raise ValueError(f"Mỗi thay đổi chỉ gồm add và reason (không để trống): {change}.")
    chosen = [tuple(change["add"]) for change in changes]
    if not set(chosen) <= set(xcfg.OBSERVED_CANDIDATES) or len(set(chosen)) != len(chosen):
        raise ValueError(f"Chỉ được chọn trong {xcfg.OBSERVED_CANDIDATES}, không lặp lại: {chosen}.")
    return [{**change, "rule": xcfg.RULE_IMPROVE} for change in changes]


def run_observed(runner: Runner, train: bool = True) -> Run:
    """Tối đa 2 thay đổi do quan sát (#6–7); ghi danh sách và lý do TRƯỚC khi chạy."""
    held = run_ablation(runner, train=False)
    steps = _observed_steps(runner)
    plan = [(describe_change(step), step["reason"]) for step in steps]
    plan = plan or [(NO_OBSERVED, NO_OBSERVED_REASON)]

    declared = [(row["change"], row["reason"]) for row in runner.rows("plan")]
    if declared and declared != plan:
        raise StepError("OBSERVED_CHANGES khác danh sách đã ghi trong xgb_runs.csv.")
    if not declared:
        if not train:
            raise StepError("Chưa ghi danh sách thay đổi do quan sát, hãy chạy lệnh observe trước.")
        runner.append(
            "plan",
            [
                {"stage": f"observed_{number}", "change": change, "reason": reason}
                for number, (change, reason) in enumerate(plan, start=1)
            ],
            runner.require_commit(),
        )
    return _run_cumulative(runner, held, steps, "observed", train)


def run_tune(runner: Runner, train: bool = True) -> list[Run]:
    """Đổi loss, rồi tune theo danh sách khai báo trước. Trả về mọi ứng viên cho cấu hình cuối."""
    xcfg = runner.xcfg
    held = run_observed(runner, train=False)

    def run(name: str, values: tuple, loss: str) -> Run:
        """Chạy một bộ tham số với một loss."""
        params = dict(zip(xcfg.TUNE_SPACE, values, strict=True))
        trial = {**held.trial, **params, "loss": loss}
        return runner.run(trial, stage="tune", change=f"{name}, {loss}", train=train)

    loss_trial = {**held.trial, "loss": xcfg.LOSS_ABSOLUTE}
    candidates = [
        held,
        runner.run(loss_trial, stage="loss", change=xcfg.LOSS_ABSOLUTE, train=train),
    ]
    for number, values in enumerate(xcfg.TUNE_PARAM_SETS, start=1):
        for loss in xcfg.LOSSES:
            candidates.append(run(f"bộ {number}", values, loss))

    n_spare = xcfg.MAX_OBSERVED_CHANGES - len(xcfg.OBSERVED_CHANGES)   # 0, 1 hoặc 2
    spare_losses = xcfg.LOSSES[:n_spare]
    if n_spare == 1:                               # chỉ dư 1: dùng loss của ứng viên tốt nhất
        spare_losses = (_rank(candidates)[0].trial["loss"],)
    for loss in spare_losses:
        candidates.append(run("bộ dự phòng", xcfg.TUNE_SPARE_SET, loss))
    return candidates


# ------------------------------------------------------------ Cấu hình cuối
def _rank(candidates: list[Run]) -> list[Run]:
    """Xếp theo MAPE tăng dần; nếu bằng hệt nhau thì cấu hình thử trước đứng trước."""
    return sorted(candidates, key=lambda run: (run.mape, run.config_no))


def close_candidates(candidates: list[Run], xcfg=xgb_settings) -> list[Run]:
    """Cấu hình tốt nhất và các cấu hình "sát nhau" với nó, theo thứ tự MAPE."""
    ranked = _rank(candidates)
    limit = xcfg.MAPE_THRESHOLD + xcfg.MAPE_TOL
    close = [run for run in ranked if run.mape - ranked[0].mape <= limit]
    return close[: xcfg.MAX_CLOSE_CONFIGS]


def run_seeds(runner: Runner, candidate: Run) -> list[Run]:
    """Các lần chạy theo quy tắc seed: 3 seed nếu có lấy mẫu, nếu không thì chỉ seed 42."""
    if not is_sampled(candidate.trial):
        return [candidate]
    others = [seed for seed in runner.cfg.FINAL_SEEDS if seed != candidate.seed]
    return [candidate] + [
        runner.run(candidate.trial, stage="seed", change=f"seed {seed}", seed=seed)
        for seed in others
    ]


def select_final(runner: Runner, candidates: list[Run]) -> tuple[list[Run], str]:
    """Chọn cấu hình cuối. Trả về các lần chạy (mỗi seed một lần) và lý do chọn."""
    close = close_candidates(candidates, runner.xcfg)
    if len(close) == 1:
        return run_seeds(runner, close[0]), "MAPE thấp nhất, không có cấu hình sát nhau."
    seed_runs = [run_seeds(runner, candidate) for candidate in close]
    best = min(
        seed_runs, key=lambda runs: (float(np.mean([r.mape for r in runs])), runs[0].config_no)
    )
    numbers = ", ".join(f"#{run.config_no}" for run in close)
    return best, f"MAPE trung bình các seed thấp nhất trong các cấu hình sát nhau: {numbers}."


def run_final(runner: Runner, explain: Callable) -> tuple[list[Run], str, pd.DataFrame]:
    """Chọn cấu hình cuối, lưu dự báo val và importance. Không dùng test, không sửa FINAL_MODELS.

    `explain(fit, val, target, score)` trả về bảng importance, ví dụ
    `xgboost_importance.compute_importance`.
    """
    runs, reason = select_final(runner, run_tune(runner, train=False))
    chosen = runs[0]
    declared = [int(row["config_no"]) for row in runner.rows("final")]
    if declared and declared != [chosen.config_no]:
        raise StepError(f"Cấu hình cuối đã ghi là {declared}, lần này lại chọn #{chosen.config_no}.")

    def score(y_pred: np.ndarray) -> float:
        """Overall MAPE trên val của một dự báo ở MW."""
        return _group_mape(runner.score_val(y_pred)[1], "overall")

    predictions, tables = {}, []
    for run in runs:
        fit, predictions[run.seed], _ = runner.refit(run)
        table = explain(fit, runner.val, run.trial["target"], score)
        info = {
            "git_commit": runner.require_commit(),
            "run_version": runner.xcfg.RUN_VERSION,
            "config_no": run.config_no,
            "seed": run.seed,
        }
        tables.append(table.assign(**info)[runner.xcfg.IMPORTANCE_COLS])
    importance = pd.concat(tables, ignore_index=True)

    # Chỉ ghi file khi mọi seed đã chạy xong
    commit = runner.require_commit()
    for seed, pred in predictions.items():
        save_predictions(pred, runner.xcfg.MODEL, "val", runner.clean, seed=seed, cfg=runner.cfg)
    _write_table(importance, Path(runner.cfg.RESULTS_DIR) / runner.xcfg.IMPORTANCE_FILE)
    if not declared:
        runner.append(
            "final",
            [
                {
                    "config_no": chosen.config_no,
                    "stage": "final",
                    "change": f"seeds: {', '.join(str(run.seed) for run in runs)}",
                    "config": trial_key(chosen.trial),
                    "val_mape": repr(float(np.mean([run.mape for run in runs]))),
                    "val_special_mape": repr(float(np.mean([run.special for run in runs]))),
                    "reason": reason,
                }
            ],
            commit,
        )
    return runs, reason, importance


# ---------------------------------------------------------------- Learning curve
def run_curve(runner: Runner) -> pd.DataFrame:
    """Train lại cấu hình đã chốt với mọi seed, lưu MAE của train và val ở mỗi vòng.

    Chỉ ghi file khi mọi seed khớp best_iteration và MAPE đã ghi. Không thêm dòng kết quả,
    không lưu dự báo, không sửa FINAL_MODELS, không dùng test.
    """
    xcfg = runner.xcfg
    locked = runner.cfg.FINAL_MODELS.get(xcfg.MODEL)
    final_configs = [row["config"] for row in runner.rows("final")]
    if locked is None or final_configs != [trial_key(locked)]:
        raise StepError("FINAL_MODELS chưa có cấu hình của A, hoặc khác dòng final trong xgb_runs.csv.")
    metric = xcfg.EVAL_METRICS[locked["loss"]]
    if (locked["target"], metric) != (xcfg.TARGET_Y, "mae"):
        raise StepError("Learning curve chỉ hỗ trợ target y (MW) và loss có metric mae.")

    seeds = runner.cfg.FINAL_SEEDS if is_sampled(locked) else (runner.cfg.SEED,)
    tables = []
    for seed in seeds:
        run = runner._find(locked, seed)
        if run is None:
            raise StepError(f"Cấu hình đã chốt chưa có kết quả của seed {seed}.")
        history = {}
        fit, _, _ = runner.refit(run, history=history)   # báo lỗi nếu MAPE không khớp
        if fit.best_iteration != run.best_iteration:
            raise StepError(
                f"Train lại #{run.config_no} (seed {seed}) ra best_iteration {fit.best_iteration}, "
                f"khác giá trị đã ghi {run.best_iteration}."
            )
        table = pd.DataFrame({f"{name}_mae": history[name][metric] for name in ("train", "val")})
        tables.append(table.assign(seed=seed, iteration=table.index)[xcfg.CURVE_COLS])

    curve = pd.concat(tables, ignore_index=True)
    runner.require_commit()                        # code có thể bị sửa trong lúc train
    _write_table(curve, Path(runner.cfg.RESULTS_DIR) / xcfg.CURVE_FILE)
    return curve
