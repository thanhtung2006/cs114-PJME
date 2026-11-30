"""Chọn ngày D, cắt cửa sổ và tạo bảng dự báo, dùng chung cho mọi model (mục 4.2, 4.4 của docs).

`clean` là bảng sạch từ `preprocess.load_clean`, index là nhãn ĐÃ TRỪ 1 GIỜ.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from config import settings

ONE_DAY = pd.Timedelta(days=1)
ONE_HOUR = np.timedelta64(1, "h")

REASON_NO_DATA = "thiếu dữ liệu"
REASON_SANDY = "Sandy"
REASON_LEAK = "rò rỉ qua nội suy"


@dataclass(frozen=True, eq=False)
class TargetDays:
    """Ngày D hợp lệ của từng tập và bảng các ngày bị loại."""

    days: dict[str, pd.DatetimeIndex]
    excluded: pd.DataFrame         # các cột: split, day, reason, detail


class Windows(NamedTuple):
    """Cửa sổ input và đích; mỗi hàng là một ngày D, theo đúng thứ tự của `days`."""

    X_raw: np.ndarray              # (N, LOOKBACK), tải MW chưa scale
    y: np.ndarray                  # (N, HORIZON), tải MW
    input_index: np.ndarray        # (N, LOOKBACK), nhãn thời gian của X_raw
    target_index: np.ndarray       # (N, HORIZON), nhãn thời gian của y


def _hour_labels(days: pd.DatetimeIndex, first: int, last: int) -> np.ndarray:
    """Nhãn các giờ từ `first` đến `last` - 1, tính từ 00:00 của mỗi ngày; shape (N, số giờ)."""
    return days.to_numpy()[:, None] + np.arange(first, last) * ONE_HOUR


def _positions(clean: pd.DataFrame, labels: np.ndarray) -> np.ndarray:
    """Vị trí của từng nhãn trong bảng sạch; -1 nếu không có."""
    return clean.index.get_indexer(labels.ravel()).reshape(labels.shape)


def _find_leaks(clean: pd.DataFrame, cfg) -> dict[pd.Timestamp, str]:
    """Tìm các ngày D có giờ nội suy trong input được tính từ giờ thuộc ngày D trở đi.

    Với giờ nội suy t, giờ bên phải dùng để nội suy là `anchor`, tức giờ đầu tiên sau t
    không phải nội suy. Ngày D bị rò rỉ khi t < D 00:00 <= anchor. Khi đó giờ 23:00 ngày D−1
    cũng là giờ nội suy có cùng anchor, nên cửa sổ input luôn chứa ít nhất một giờ bị rò rỉ.
    """
    interpolated = clean[cfg.IMPUTED_COL] == cfg.IMPUTED_INTERPOLATED
    anchors = pd.Series(clean.index.where(~interpolated), index=clean.index).bfill()
    leaks = {}
    for t, anchor in anchors[interpolated].dropna().items():
        for day in pd.date_range(t.normalize() + ONE_DAY, anchor.normalize(), freq="D"):
            leaks[day] = f"giờ {t} được nội suy từ giờ {anchor}"   # giữ giờ gần D nhất
    return leaks


def get_target_days(clean: pd.DataFrame, cfg=settings) -> TargetDays:
    """Trả về ngày D hợp lệ của từng tập, kèm bảng các ngày bị loại và lý do."""
    leaks = _find_leaks(clean, cfg)
    lookback = pd.Timedelta(hours=cfg.LOOKBACK)
    last_hour = pd.Timedelta(hours=cfg.HORIZON - 1)
    days_by_split, rows = {}, []

    for split, (first, last) in cfg.SPLITS.items():
        candidates = pd.date_range(first, last, freq="D")
        positions = _positions(clean, _hour_labels(candidates, -cfg.LOOKBACK, cfg.HORIZON))
        has_data = (positions >= 0).all(axis=1)
        # Cửa sổ input hoặc 24 giờ của D giao với giai đoạn Sandy; chỉ áp dụng cho train
        touches_sandy = (
            (split == "train")
            & (candidates - lookback <= cfg.SANDY_END)
            & (candidates + last_hour >= cfg.SANDY_START)
        )

        valid = []
        for day, ok, sandy in zip(candidates, has_data, touches_sandy):
            reasons = {}
            if not ok:
                reasons[REASON_NO_DATA] = "không đủ input hoặc 24 giờ của ngày D"
            if sandy:
                reasons[REASON_SANDY] = f"giao với {cfg.SANDY_START} đến {cfg.SANDY_END}"
            if day in leaks:
                reasons[REASON_LEAK] = leaks[day]
            if reasons:
                rows.append((split, day, "; ".join(reasons), "; ".join(reasons.values())))
            else:
                valid.append(day)
        days_by_split[split] = pd.DatetimeIndex(valid)

    excluded = pd.DataFrame(rows, columns=["split", "day", "reason", "detail"])
    excluded["day"] = pd.to_datetime(excluded["day"])   # giữ kiểu thời gian cả khi bảng rỗng
    return TargetDays(days=days_by_split, excluded=excluded)


def make_windows(clean: pd.DataFrame, days: pd.DatetimeIndex) -> Windows:
    """Cắt cửa sổ input và đích cho từng ngày D; thứ tự hàng theo đúng `days`."""
    days = pd.DatetimeIndex(days)
    if not (days == days.normalize()).all():
        raise ValueError("Mỗi phần tử của days phải là 00:00 của một ngày.")

    input_index = _hour_labels(days, -settings.LOOKBACK, 0)
    target_index = _hour_labels(days, 0, settings.HORIZON)
    input_pos, target_pos = _positions(clean, input_index), _positions(clean, target_index)
    has_data = (input_pos >= 0).all(axis=1) & (target_pos >= 0).all(axis=1)
    if not has_data.all():
        missing = [f"{day:%Y-%m-%d}" for day in days[~has_data][:3]]
        raise ValueError(f"{(~has_data).sum()} ngày thiếu dữ liệu, ví dụ: {missing}.")

    load = clean[settings.LOAD_COL].to_numpy()
    return Windows(
        X_raw=load[input_pos],
        y=load[target_pos],
        input_index=input_index,
        target_index=target_index,
    )


def to_predictions(
    target_index: np.ndarray, y_pred: np.ndarray, clean: pd.DataFrame
) -> pd.DataFrame:
    """Đổi dự báo (N, HORIZON), đơn vị MW, thành bảng datetime, y_true, y_pred."""
    target_index = np.asarray(target_index)
    y_pred = np.asarray(y_pred, dtype="float64")
    if target_index.ndim != 2 or target_index.shape[1] != settings.HORIZON:
        raise ValueError(f"target_index có shape {target_index.shape}, cần (N, {settings.HORIZON}).")
    if y_pred.shape != target_index.shape:
        raise ValueError(f"y_pred có shape {y_pred.shape}, cần {target_index.shape}.")
    positions = _positions(clean, target_index).ravel()
    if (positions < 0).any():
        raise ValueError(f"{(positions < 0).sum()} nhãn thời gian không có trong file sạch.")

    values = [
        target_index.ravel(),
        clean[settings.LOAD_COL].to_numpy()[positions],
        y_pred.ravel(),
    ]
    pred = pd.DataFrame(dict(zip(settings.PRED_COLS, values)))
    return pred.sort_values(settings.PRED_COLS[0], kind="stable").reset_index(drop=True)
