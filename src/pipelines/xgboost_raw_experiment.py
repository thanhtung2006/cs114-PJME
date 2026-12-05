"""Quy trình thực nghiệm của model B (XGBoost-raw): 16 cấu hình khai báo trước, rồi cấu hình cuối.

Luật và thứ tự: mục 4.5 và 5B của docs. Module chỉ dùng train và val, không dùng test.
Dùng lại phần chạy, ghi kết quả và chọn cấu hình cuối của A (`xgboost_experiment`):
`Runner` (dùng lại kết quả đã ghi, chặn khi quá MAX_CONFIGS, bắt buộc commit),
`select_final` (luật "sát nhau") và `run_seeds` (quy tắc seed). Không import xgboost:
hàm train và hàm tính importance được truyền vào.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from config import xgb_raw_settings
from src.evaluate import save_predictions
from src.pipelines.xgboost_experiment import (
    Run,
    Runner,
    StepError,
    _group_mape,
    _write_table,
    is_sampled,
    runs_table,
    select_final,
    trial_key,
)


# ------------------------------------------------------------------ Cấu hình
def planned_trials(rcfg=xgb_raw_settings) -> list[tuple[dict, dict]]:
    """(dòng khai báo, cấu hình đầy đủ) của 16 cấu hình, theo thứ tự chạy.

    Báo lỗi nếu số cấu hình khác MAX_CONFIGS hoặc có hai cấu hình trùng nhau.
    """
    plan = [(entry, {**rcfg.BASE_TRIAL, **entry["params"]}) for entry in rcfg.PLANNED_CONFIGS]
    keys = [trial_key(trial) for _, trial in plan]
    if len(plan) != rcfg.MAX_CONFIGS or len(set(keys)) != len(keys):
        raise ValueError(f"Cần đúng {rcfg.MAX_CONFIGS} cấu hình khác nhau, có {len(set(keys))}.")
    return plan


def list_configs(rcfg=xgb_raw_settings, cfg=settings) -> pd.DataFrame:
    """Bảng 16 cấu hình để in. Không đọc dữ liệu, không train, không ghi file."""
    rows = []
    for number, (entry, trial) in enumerate(planned_trials(rcfg), start=1):
        sampled = is_sampled(trial)
        rows.append(
            {
                "config_no": number,
                "stage": entry["stage"],
                "param_set": entry["param_set"],
                "loss": trial["loss"],
                **{name: trial[name] for name in rcfg.TUNE_SPACE},
                "sampled": sampled,
                "final_seeds": len(cfg.FINAL_SEEDS) if sampled else 1,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Các bước chạy
def _run_config(runner: Runner, number: int, train: bool) -> Run:
    """Chạy (hoặc đọc lại) cấu hình #number, seed 42; kiểm tra số thứ tự đã ghi."""
    entry, trial = planned_trials(runner.xcfg)[number - 1]
    run = runner.run(trial, stage=entry["stage"], change=entry["change"], train=train)
    if run.config_no != number:
        raise StepError(
            f"Cấu hình '{entry['change']}' được ghi là #{run.config_no}, theo khai báo phải là "
            f"#{number}. Các cấu hình phải chạy đúng thứ tự ở mục 5B."
        )
    return run


def run_baseline(runner: Runner, train: bool = True) -> Run:
    """Cấu hình #1: mốc, BASE_PARAMS của A, reg:squarederror."""
    return _run_config(runner, 1, train)


def run_tune(runner: Runner, train: bool = True) -> list[Run]:
    """Cấu hình #2–16 theo đúng thứ tự khai báo. Trả về cả 16 cấu hình làm ứng viên."""
    candidates = [run_baseline(runner, train=False)]
    for number in range(2, runner.xcfg.MAX_CONFIGS + 1):
        candidates.append(_run_config(runner, number, train))
    return candidates


def run_final(runner: Runner, explain: Callable) -> tuple[list[Run], str, pd.DataFrame]:
    """Chọn cấu hình cuối, lưu dự báo val và importance. Không dùng test, không sửa FINAL_MODELS.

    Giống `run_final` của A, chỉ khác danh sách ứng viên (16 cấu hình của B).
    `explain(fit, val, target, score)` trả về bảng importance, ví dụ
    `xgboost_raw_importance.compute_raw_importance`.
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
