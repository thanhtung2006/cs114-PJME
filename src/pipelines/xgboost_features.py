"""Feature và biến đổi target của model A (mục 5A của docs).

Mọi feature từ tải chỉ được tính từ `X_raw` (168 giờ, kết thúc lúc 23:00 ngày D−1).
Feature lịch lấy từ `make_calendar_features` và chọn theo tên. Không hàm nào ở đây nhận
`y` hay bảng sạch, nên feature không thể dùng tải của ngày D.
"""

import numpy as np
import pandas as pd

from config import settings as cfg
from config import xgb_settings as xcfg
from src.calendar_features import make_calendar_features

N_PAST_DAYS = cfg.LOOKBACK // cfg.HORIZON


def _split_days(X_raw: np.ndarray) -> np.ndarray:
    """Đổi (N, 168) thành (N, 7, 24); [:, -k] là ngày D−k."""
    X_raw = np.asarray(X_raw, dtype="float64")
    if X_raw.ndim != 2 or X_raw.shape[1] != cfg.LOOKBACK:
        raise ValueError(f"X_raw có shape {X_raw.shape}, cần (N, {cfg.LOOKBACK}).")
    return X_raw.reshape(len(X_raw), N_PAST_DAYS, cfg.HORIZON)


def mean_previous_day(X_raw: np.ndarray) -> np.ndarray:
    """M(1): trung bình 24 giờ của ngày D−1; shape (N,), đơn vị MW."""
    return _split_days(X_raw)[:, -1].mean(axis=1)


def make_load_features(X_raw: np.ndarray) -> dict[str, np.ndarray]:
    """Tạo mọi feature từ tải; mỗi feature có shape (N, 24), cột h là giờ đích h.

    Giá trị thiếu duy nhất là `load_d1_h_plus1` ở h = 23, vì giờ h+1 khi đó thuộc ngày D.
    """
    by_day = _split_days(X_raw)
    day_1 = by_day[:, -1]
    mean_1 = mean_previous_day(X_raw)
    lag_24, lag_48, lag_168 = by_day[:, -1], by_day[:, -2], by_day[:, -7]
    # h = 0: giờ h−1 là 23:00 ngày D−2. h = 23: giờ h+1 thuộc ngày D nên để NaN
    hour_before = np.column_stack([by_day[:, -2, -1], day_1[:, :-1]])
    hour_after = np.column_stack([day_1[:, 1:], np.full(len(day_1), np.nan)])

    def per_day(values: np.ndarray) -> np.ndarray:
        """Lặp lại một giá trị của ngày cho 24 giờ đích."""
        return np.repeat(values[:, None], cfg.HORIZON, axis=1)

    return {
        "lag_24": lag_24,
        "lag_48": lag_48,
        "lag_168": lag_168,
        "same_hour_mean_7d": by_day.mean(axis=1),
        "load_d1_h_minus1": hour_before,
        "load_d1_h_plus1": hour_after,
        "mean_d1": per_day(mean_1),
        "max_d1": per_day(day_1.max(axis=1)),
        "min_d1": per_day(day_1.min(axis=1)),
        "last_23h": per_day(day_1[:, -1]),
        "peak_hour_d1": per_day(day_1.argmax(axis=1)),   # bằng nhau thì lấy giờ sớm hơn
        "range_d1": per_day(day_1.max(axis=1) - day_1.min(axis=1)),
        "trend_d1_vs_prev6": per_day(mean_1 / by_day[:, :-1].mean(axis=(1, 2))),
        "diff_24_168": lag_24 - lag_168,
    }


def build_features(
    X_raw: np.ndarray, target_index: np.ndarray, names: list[str], xcfg=xcfg
) -> pd.DataFrame:
    """Tạo bảng (N × 24 dòng) gồm đúng các cột `names`; dòng 24·i + h là giờ h của ngày thứ i."""
    target_index = np.asarray(target_index)
    if target_index.shape != (len(X_raw), cfg.HORIZON):
        raise ValueError(
            f"target_index có shape {target_index.shape}, cần ({len(X_raw)}, {cfg.HORIZON})."
        )
    allowed = [name for group in xcfg.FEATURE_GROUPS.values() for name in group]
    unknown = [name for name in names if name not in allowed]
    if unknown or not names or len(set(names)) != len(names):
        raise ValueError(f"Danh sách feature rỗng, bị trùng hoặc có tên không hợp lệ: {unknown}.")

    load = make_load_features(X_raw)
    calendar = make_calendar_features(pd.DatetimeIndex(target_index.ravel()))
    columns = {
        name: load[name].ravel() if name in load else calendar[name].to_numpy() for name in names
    }
    return pd.DataFrame(columns, columns=list(names))


def _target_scale(X_raw: np.ndarray, target: str) -> np.ndarray:
    """Số mà target của từng ngày được chia cho; shape (N, 1)."""
    if target == xcfg.TARGET_Y:
        return np.ones((len(X_raw), 1))
    if target == xcfg.TARGET_RATIO:
        return mean_previous_day(X_raw)[:, None]
    raise ValueError(f"target = {target!r}, cần một trong {xcfg.TARGETS}.")


def transform_target(y: np.ndarray, X_raw: np.ndarray, target: str) -> np.ndarray:
    """Đổi y (N, 24), đơn vị MW, sang target dùng khi train."""
    return np.asarray(y, dtype="float64") / _target_scale(X_raw, target)


def restore_target(values: np.ndarray, X_raw: np.ndarray, target: str) -> np.ndarray:
    """Đổi dự báo (N, 24) của model về MW."""
    return np.asarray(values, dtype="float64") * _target_scale(X_raw, target)
