"""Dự báo test chính thức của cấu hình A đã chốt (mục 4.5 và 5A của docs, bản 27).

Tách khỏi `xgboost_experiment` để module đó vẫn chỉ dùng train và val. Không import xgboost:
hàm dự báo trên một tập (`predict`) được truyền vào, nên test luồng chạy không cần train thật.

Thứ tự:
1. Cấu hình lấy từ FINAL_MODELS["xgb"] và phải khớp dòng final trong xgb_runs.csv.
2. `require_first_test_run`: cổng test đã mở, code đã commit, chưa chạy test lần nào.
3. Với MỌI seed: train lại trên train (early stopping trên val), phải cùng best_iteration và dự
   báo val lệch tối đa REFIT_PRED_TOL_MW so với predictions/xgb_val_seed<k>.csv.
4. Chỉ khi mọi seed đạt mới tạo cửa sổ test, dự báo và đánh giá qua `evaluate(..., allow_test=True)`.
5. Chỉ ghi khi mọi seed đã tính xong: dự báo test, 1 dòng log_result có cột test mỗi seed,
   và results/xgb_test_metrics.csv.
"""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.evaluate import (
    evaluate,
    load_predictions,
    log_result,
    prediction_path,
    require_first_test_run,
    save_predictions,
    save_test_metrics,
)
from src.make_samples import Windows, get_target_days, make_windows, to_predictions
from src.pipelines.xgboost_experiment import (
    Runner,
    StepError,
    _group_mape,
    hardware_name,
    is_sampled,
    trial_key,
)

# predict(fit, windows, trial) -> dự báo (N, 24) ở MW, chỉ dùng các cây đến best_iteration
Predictor = Callable[[object, Windows, dict], np.ndarray]


class SeedCheck(NamedTuple):
    """Kết quả train lại một seed trước khi dự báo test."""

    seed: int
    fit: object
    val_metrics: pd.DataFrame
    best_iteration: int
    val_gap_mw: float


def prediction_gap(new: pd.DataFrame, ref: pd.DataFrame, cfg) -> float:
    """Lệch tối đa (MW) của y_pred giữa hai bảng dự báo; báo lỗi nếu khác giờ hoặc khác y_true."""
    time_col, true_col, pred_col = cfg.PRED_COLS
    if len(new) != len(ref) or not (new[time_col].to_numpy() == ref[time_col].to_numpy()).all():
        raise StepError("Dự báo val khi train lại và file đã lưu không cùng các giờ.")
    if not np.allclose(new[true_col].to_numpy(), ref[true_col].to_numpy(), rtol=0, atol=1e-9):
        raise StepError("Dự báo val khi train lại và file đã lưu có y_true khác nhau.")
    return float(np.abs(new[pred_col].to_numpy() - ref[pred_col].to_numpy()).max())


def locked_trial(runner: Runner) -> dict:
    """Cấu hình trong FINAL_MODELS; báo lỗi nếu chưa chốt hoặc khác dòng final trong xgb_runs.csv."""
    locked = runner.cfg.FINAL_MODELS.get(runner.xcfg.MODEL)
    final_configs = [row["config"] for row in runner.rows("final")]
    if locked is None or final_configs != [trial_key(locked)]:
        raise StepError("FINAL_MODELS chưa có cấu hình của A, hoặc khác dòng final trong xgb_runs.csv.")
    return locked


def check_seeds(runner: Runner, locked: dict, seeds: tuple[int, ...]) -> list[SeedCheck]:
    """Train lại mọi seed và kiểm tra với kết quả đã lưu. Chỉ dùng train và val."""
    model, cfg = runner.xcfg.MODEL, runner.cfg
    checks = []
    for seed in seeds:
        run = runner._find(locked, seed)
        if run is None:
            raise StepError(f"Cấu hình đã chốt chưa có kết quả của seed {seed}.")
        fit, val_pred, val_metrics = runner.refit(run)     # báo lỗi nếu MAPE không khớp
        if fit.best_iteration != run.best_iteration:
            raise StepError(
                f"Train lại #{run.config_no} (seed {seed}) ra best_iteration {fit.best_iteration}, "
                f"khác giá trị đã ghi {run.best_iteration}."
            )
        saved = load_predictions(prediction_path(model, "val", seed, cfg), cfg)
        gap = prediction_gap(val_pred, saved, cfg)
        if gap > runner.xcfg.REFIT_PRED_TOL_MW:
            raise StepError(
                f"Train lại #{run.config_no} (seed {seed}): dự báo val lệch tối đa {gap:.6f} MW so với "
                f"file đã lưu, vượt ngưỡng {runner.xcfg.REFIT_PRED_TOL_MW} MW."
            )
        checks.append(SeedCheck(seed, fit, val_metrics, fit.best_iteration, gap))
    return checks


def run_test(runner: Runner, predict: Predictor) -> pd.DataFrame:
    """Chạy test chính thức của A và ghi kết quả; trả về bảng theo seed."""
    model, cfg, clean = runner.xcfg.MODEL, runner.cfg, runner.clean
    locked = locked_trial(runner)
    seeds = cfg.FINAL_SEEDS if is_sampled(locked) else (cfg.SEED,)
    require_first_test_run(model, len(seeds), cfg)
    checks = check_seeds(runner, locked, seeds)

    # Mọi seed đã đạt: tới đây mới tạo cửa sổ test
    test = make_windows(clean, get_target_days(clean, cfg).days["test"])
    outputs = []
    for check in checks:
        pred = to_predictions(test.target_index, predict(check.fit, test, locked), clean)
        metrics = evaluate(pred, "test", clean, cfg, model=model, allow_test=True)
        outputs.append((check, pred, metrics))

    # Chỉ ghi khi mọi seed đã tính xong, và code không bị sửa trong lúc chạy
    commit = runner.require_commit()
    n_configs = len(runner.tried_configs())
    rows = []
    for check, pred, metrics in outputs:
        save_predictions(pred, model, "test", clean, seed=check.seed, cfg=cfg)
        row = log_result(
            model, locked, check.val_metrics, loss=locked["loss"], seed=check.seed,
            n_configs=n_configs, train_seconds=check.fit.train_seconds,
            hardware=hardware_name(locked), test_metrics=metrics, cfg=cfg,
        )
        rows.append({
            "seed": check.seed,
            "best_iteration": check.best_iteration,
            "val_gap_mw": check.val_gap_mw,
            "val_mape": _group_mape(check.val_metrics, "overall"),
            **{name: row[name] for name in ("test_mape", "test_mae", "test_rmse", "test_mape_2017")},
        })
    save_test_metrics(model, {check.seed: metrics for check, _, metrics in outputs}, commit, cfg)
    return pd.DataFrame(rows)
