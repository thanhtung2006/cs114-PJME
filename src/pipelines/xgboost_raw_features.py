"""Feature thô của model B (mục 5B của docs): 168 tải thô, lịch dạng thô của giờ đích, cờ lễ D−1…D−7.

Không có feature tự thiết kế. Tải chỉ lấy từ `X_raw` (168 giờ, kết thúc lúc 23:00 ngày D−1).
Cột lịch lấy từ `make_calendar_features` và chọn theo tên. Không hàm nào ở đây nhận `y` hay
bảng sạch, nên feature không thể dùng tải của ngày D.
"""

import numpy as np
import pandas as pd

from config import settings as cfg
from config import xgb_raw_settings as rcfg
from src.calendar_features import make_calendar_features

ONE_HOUR = pd.Timedelta(hours=1)
ONE_DAY = pd.Timedelta(days=1)


def _check_inputs(X_raw: np.ndarray, target_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kiểm tra shape, và mỗi hàng của `target_index` là 24 giờ liên tiếp từ 00:00 của một ngày."""
    X_raw = np.asarray(X_raw, dtype="float64")
    if X_raw.ndim != 2 or X_raw.shape[1] != cfg.LOOKBACK:
        raise ValueError(f"X_raw có shape {X_raw.shape}, cần (N, {cfg.LOOKBACK}).")
    target_index = np.asarray(target_index, dtype="datetime64[ns]")
    if target_index.shape != (len(X_raw), cfg.HORIZON):
        raise ValueError(
            f"target_index có shape {target_index.shape}, cần ({len(X_raw)}, {cfg.HORIZON})."
        )
    days = pd.DatetimeIndex(target_index[:, 0])
    expected = days.to_numpy()[:, None] + np.arange(cfg.HORIZON) * ONE_HOUR
    if not (days == days.normalize()).all() or not (target_index == expected).all():
        raise ValueError("Mỗi hàng của target_index phải là 24 giờ liên tiếp, bắt đầu lúc 00:00.")
    return X_raw, target_index


def past_holidays(days: pd.DatetimeIndex, rcfg=rcfg) -> pd.DataFrame:
    """Cờ `is_holiday` của các ngày D−1…D−7, lấy từ `calendar_features`; mỗi hàng là một ngày D."""
    days = pd.DatetimeIndex(days)
    n_past = len(rcfg.PAST_HOLIDAY_COLS)
    labels = pd.DatetimeIndex(
        (days.to_numpy()[:, None] - np.arange(1, n_past + 1) * ONE_DAY).ravel()
    )
    flags = make_calendar_features(labels)[rcfg.HOLIDAY_SOURCE_COL].to_numpy()
    return pd.DataFrame(flags.reshape(len(days), n_past), columns=rcfg.PAST_HOLIDAY_COLS)


def build_raw_features(X_raw: np.ndarray, target_index: np.ndarray, rcfg=rcfg) -> pd.DataFrame:
    """Tạo bảng (N × 24 dòng) gồm đúng 180 cột `rcfg.FEATURES`; dòng 24·i + h là giờ h của ngày i."""
    X_raw, target_index = _check_inputs(X_raw, target_index)
    if len(rcfg.LOAD_COLS) != X_raw.shape[1]:
        raise ValueError(f"Cần {X_raw.shape[1]} cột tải, config có {len(rcfg.LOAD_COLS)}.")

    # Tải và cờ lễ không đổi trong một ngày, nên lặp lại cho cả 24 giờ đích
    load = pd.DataFrame(np.repeat(X_raw, cfg.HORIZON, axis=0), columns=rcfg.LOAD_COLS)
    labels = pd.DatetimeIndex(target_index.ravel())
    calendar = make_calendar_features(labels)[rcfg.CAL_COLS].reset_index(drop=True)
    holidays = past_holidays(pd.DatetimeIndex(target_index[:, 0]), rcfg)
    holidays = holidays.loc[holidays.index.repeat(cfg.HORIZON)].reset_index(drop=True)

    table = pd.concat([load, calendar, holidays], axis=1)
    if list(table.columns) != list(rcfg.FEATURES):
        raise ValueError("Thứ tự cột khác FEATURES trong config.")
    return table


def make_raw_features(
    X_raw: np.ndarray, target_index: np.ndarray, trial: dict, rcfg=rcfg
) -> pd.DataFrame:
    """Hàm tạo feature của B để truyền cho `fit_model` (tham số `make_features`).

    Cột `features` và `cal_cols` của cấu hình chỉ là tên bộ cột, nên phải khớp đúng config;
    nếu không thì báo lỗi thay vì train với bộ cột khác bộ đã ghi.
    """
    if trial["features"] != rcfg.FEATURE_SET or list(trial["cal_cols"]) != list(rcfg.CAL_COLS):
        raise ValueError(
            f"Cấu hình cần features = {rcfg.FEATURE_SET!r} và cal_cols = {rcfg.CAL_COLS}, "
            f"nhận được {trial['features']!r} và {trial['cal_cols']}."
        )
    return build_raw_features(X_raw, target_index, rcfg)
