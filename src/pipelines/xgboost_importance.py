"""Feature importance của cấu hình A cuối, chỉ trên val (mục 5A của docs).

CHỈ dùng để giải thích, không dùng để sửa bộ feature. Khi đọc kết quả cần nhớ:
- Gain và SHAP bị chia sẻ giữa các feature tương quan.
- Với target y / M(1), gain và SHAP đo trên thang tỷ lệ. Permutation không xáo trộn M(1)
  dùng để đổi dự báo về MW.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from config import settings as cfg
from config import xgb_settings as xcfg
from src.make_samples import Windows
from src.pipelines.xgboost_model import FitResult, best_range, make_dmatrix, predict_mw

VALUE_COLS = ["method", "unit", "level", "level_value", "name", "repeat", "value"]


def _table(rows: list[tuple]) -> pd.DataFrame:
    """Bảng importance với các cột VALUE_COLS."""
    table = pd.DataFrame(rows, columns=VALUE_COLS)
    return table.astype({"repeat": "Int64"})   # số nguyên, cho phép để trống


def gain_importance(fit: FitResult) -> pd.DataFrame:
    """Gain trung bình và tổng gain của từng feature, chỉ tính các cây đến best_iteration."""
    first, last = best_range(fit.best_iteration)
    booster = fit.booster[first:last]
    rows = []
    for kind in ("gain", "total_gain"):
        scores = booster.get_score(importance_type=kind)   # không có feature chưa từng được dùng
        rows += [
            (kind, "loss_reduction", "overall", "all", name, None, float(scores.get(name, 0.0)))
            for name in fit.X_val.columns
        ]
    return _table(rows)


def shap_values(fit: FitResult) -> np.ndarray:
    """SHAP của từng dòng val; cột cuối là bias, tổng mỗi dòng là dự báo trên thang target."""
    return fit.booster.predict(
        make_dmatrix(fit.X_val),
        pred_contribs=True,
        iteration_range=best_range(fit.best_iteration),
    )


def shap_importance(fit: FitResult, target_index: np.ndarray, target: str) -> pd.DataFrame:
    """Mean |SHAP| theo feature: chung, theo giờ và theo mùa, trên mọi giờ của val."""
    absolute = pd.DataFrame(np.abs(shap_values(fit)[:, :-1]), columns=fit.X_val.columns)
    index = pd.DatetimeIndex(np.asarray(target_index).ravel())
    masks = [("overall", "all", np.ones(len(index), dtype=bool))]
    masks += [("hour", str(hour), index.hour == hour) for hour in range(cfg.HORIZON)]
    masks += [("season", name, index.month.isin(months)) for name, months in cfg.SEASONS.items()]

    unit = "MW" if target == xcfg.TARGET_Y else "ratio_to_m1"
    rows = []
    for level, value, mask in masks:
        if mask.any():
            means = absolute[mask].mean()
            rows += [("shap", unit, level, value, name, None, float(means[name])) for name in means.index]
    return _table(rows)


def permutation_importance(
    fit: FitResult,
    X_raw: np.ndarray,
    target: str,
    score: Callable[[np.ndarray], float],
    xcfg=xcfg,
) -> pd.DataFrame:
    """Mức tăng MAPE (điểm phần trăm) khi xáo trộn cả nhóm feature.

    `score` nhận dự báo (N, 24) ở MW và trả về overall MAPE trên val, tính qua `evaluate`.
    Mọi cột trong nhóm dùng cùng hoán vị; các nhóm và các seed của model dùng chung hoán vị.
    """
    groups = {
        group: [name for name in names if name in fit.X_val.columns]
        for group, names in xcfg.FEATURE_GROUPS.items()
    }
    missing = set(fit.X_val.columns) - {name for names in groups.values() for name in names}
    if missing:
        raise ValueError(f"Feature chưa thuộc nhóm nào trong FEATURE_GROUPS: {sorted(missing)}.")

    baseline = score(fit.y_pred)
    rows = []
    for repeat in range(xcfg.PERMUTATION_REPEATS):
        order = np.random.default_rng([cfg.SEED, repeat]).permutation(len(fit.X_val))
        for group, names in groups.items():
            if not names:
                continue
            shuffled = fit.X_val.copy()
            shuffled[names] = fit.X_val[names].to_numpy()[order]
            y_pred = predict_mw(fit.booster, shuffled, fit.best_iteration, X_raw, target)
            increase = score(y_pred) - baseline
            rows.append(
                ("permutation", "mape_increase_pp", "overall", "all", group, repeat, increase)
            )
    return _table(rows)


def compute_importance(
    fit: FitResult, val: Windows, target: str, score: Callable[[np.ndarray], float]
) -> pd.DataFrame:
    """Gộp gain, SHAP và permutation của một lần train."""
    return pd.concat(
        [
            gain_importance(fit),
            shap_importance(fit, val.target_index, target),
            permutation_importance(fit, val.X_raw, target, score),
        ],
        ignore_index=True,
    )
