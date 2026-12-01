"""Train và dự báo của model A, dùng API gốc của xgboost (mục 5A của docs).

Cần cài requirements-xgb.txt. `trial` là dict mô tả một cấu hình, không gồm seed.
"""

import time
from typing import NamedTuple

import numpy as np
import pandas as pd
import xgboost as xgb

from config import settings as cfg
from config import xgb_settings as xcfg
from src.make_samples import Windows
from src.pipelines.xgboost_features import build_features, restore_target, transform_target

# Các key của trial không truyền thẳng vào tham số của xgboost
NON_BOOSTER_KEYS = ("features", "target", "loss", "max_trees", "early_stopping_rounds")


class FitResult(NamedTuple):
    """Kết quả của một lần train."""

    y_pred: np.ndarray             # (N_val, 24), dự báo val, đơn vị MW
    best_iteration: int
    hit_cap: bool                  # True nếu hết số cây tối đa mà chưa dừng sớm
    train_seconds: float
    booster: xgb.Booster           # còn chứa các cây sau best_iteration
    X_val: pd.DataFrame


def make_dmatrix(X: pd.DataFrame, label: np.ndarray | None = None) -> xgb.DMatrix:
    """Đổi bảng feature thành DMatrix, giữ tên cột."""
    return xgb.DMatrix(X.to_numpy("float32"), label=label, feature_names=list(X.columns))


def best_range(best_iteration: int) -> tuple[int, int]:
    """Khoảng cây được dùng. `Booster.predict` mặc định dùng MỌI cây, nên luôn phải truyền."""
    return 0, best_iteration + 1


def predict_mw(
    booster: xgb.Booster, X: pd.DataFrame, best_iteration: int, X_raw: np.ndarray, target: str
) -> np.ndarray:
    """Dự báo (N, 24), đơn vị MW, chỉ dùng các cây đến best_iteration."""
    raw = booster.predict(make_dmatrix(X), iteration_range=best_range(best_iteration))
    return restore_target(raw.reshape(-1, cfg.HORIZON), X_raw, target)


def fit_model(
    trial: dict, train: Windows, val: Windows, seed: int, history: dict | None = None
) -> FitResult:
    """Train trên train, early stopping theo loss của model trên val, rồi dự báo val.

    Nếu truyền dict `history` thì ghi loss của train và val ở mỗi vòng vào đó, dạng
    {"train": {metric: [...]}, "val": {metric: [...]}}. Kết quả train không đổi.
    """
    target = trial["target"]
    X_train = build_features(train.X_raw, train.target_index, trial["features"])
    X_val = build_features(val.X_raw, val.target_index, trial["features"])
    params = {key: value for key, value in trial.items() if key not in NON_BOOSTER_KEYS}
    params |= {
        "objective": trial["loss"],
        "eval_metric": xcfg.EVAL_METRICS[trial["loss"]],
        "seed": seed,
    }

    start = time.perf_counter()
    dtrain = make_dmatrix(X_train, transform_target(train.y, train.X_raw, target).ravel())
    dval = make_dmatrix(X_val, transform_target(val.y, val.X_raw, target).ravel())
    evals = [(dval, "val")]
    if history is not None:
        evals.insert(0, (dtrain, "train"))   # val phải đứng cuối vì xgboost dừng sớm theo phần tử cuối
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=trial["max_trees"],
        evals=evals,
        evals_result=history,
        early_stopping_rounds=trial["early_stopping_rounds"],
        verbose_eval=False,
    )
    train_seconds = time.perf_counter() - start

    best = int(booster.best_iteration)
    return FitResult(
        y_pred=predict_mw(booster, X_val, best, val.X_raw, target),
        best_iteration=best,
        # Dừng sớm cần thêm đúng early_stopping_rounds cây sau cây tốt nhất
        hit_cap=best + trial["early_stopping_rounds"] >= trial["max_trees"],
        train_seconds=train_seconds,
        booster=booster,
        X_val=X_val,
    )
