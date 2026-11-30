"""Feature lịch dùng chung cho mọi model (mục 4.3 của docs).

Index đầu vào phải là nhãn ĐÃ TRỪ 1 GIỜ. Module không tự trừ thêm.
Giá trị của mỗi nhãn chỉ phụ thuộc vào chính nhãn đó, không phụ thuộc vào phạm vi của index.
"""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import Holiday, USFederalHolidayCalendar

from config import settings as cfg

SATURDAY = 5                               # quy ước của pandas: thứ Hai = 0
ONE_DAY = pd.Timedelta(days=1)


def _rules_with_observance() -> list[Holiday]:
    """Các ngày lễ có quy tắc nghỉ bù trong lịch liên bang Mỹ."""
    return [rule for rule in USFederalHolidayCalendar.rules if rule.observance is not None]


def _actual_dates(rule: Holiday, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Ngày lễ thật: cùng quy tắc của lịch liên bang nhưng bỏ phần nghỉ bù."""
    if rule.observance is None:
        return rule.dates(start, end)
    actual_rule = Holiday(
        rule.name,
        month=rule.month,
        day=rule.day,
        start_date=rule.start_date,
        end_date=rule.end_date,
    )
    return actual_rule.dates(start, end)


def holiday_dates(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Các ngày là ngày lễ thật HOẶC ngày nghỉ bù trong [start, end]."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    dates = USFederalHolidayCalendar().holidays(start, end)
    for rule in _rules_with_observance():
        dates = dates.union(_actual_dates(rule, start, end))
    return dates


def _named_actual_dates(
    names: tuple[str, ...], start: pd.Timestamp, end: pd.Timestamp
) -> pd.DatetimeIndex:
    """Ngày lễ thật của các lễ có tên trong `names`; báo lỗi nếu lịch không có tên đó."""
    rules = {rule.name: rule for rule in USFederalHolidayCalendar.rules}
    missing = [name for name in names if name not in rules]
    if missing:
        raise ValueError(f"USFederalHolidayCalendar không có lễ {missing}. Các lễ hiện có: {list(rules)}.")
    dates = pd.DatetimeIndex([])
    for name in names:
        dates = dates.union(_actual_dates(rules[name], start, end))
    return dates


def list_observed_shifts(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Liệt kê các ngày lễ thật khác ngày nghỉ bù, có ít nhất một trong hai ngày thuộc [start, end]."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    rows = []
    for rule in _rules_with_observance():
        # Nới 1 ngày mỗi phía vì ngày nghỉ bù cách ngày thật đúng 1 ngày
        for actual in _actual_dates(rule, start - ONE_DAY, end + ONE_DAY):
            observed = rule.observance(actual)
            in_range = start <= actual <= end or start <= observed <= end
            if observed != actual and in_range:
                rows.append({"holiday": rule.name, "actual": actual, "observed": observed})
    table = pd.DataFrame(rows, columns=["holiday", "actual", "observed"])
    return table.sort_values("actual").reset_index(drop=True)


def _is_month_day(day: pd.DatetimeIndex, month_days: tuple[tuple[int, int], ...]) -> np.ndarray:
    """True nếu (tháng, ngày) nằm trong `month_days`."""
    return np.isin(day.month * 100 + day.day, [month * 100 + d for month, d in month_days])


def make_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Tạo đủ các cột lịch (thô, sin/cos, ngày đặc biệt) từ index đã trừ 1 giờ."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index phải là pd.DatetimeIndex.")
    if index.tz is not None:
        raise ValueError("index không được có múi giờ.")
    if len(index) == 0 or index.hasnans:
        raise ValueError("index không được rỗng hoặc chứa NaT.")

    # Tra ngày lễ từ trước ngày đầu của index, để các cột nhìn về quá khứ không thiếu ngày lễ
    day = index.normalize()
    first, last = day.min() - cfg.HOLIDAY_LOOKBACK_DAYS * ONE_DAY, day.max()
    holidays = holiday_dates(first, last)

    out = pd.DataFrame(index=index)
    out["hour"] = index.hour
    out["dayofweek"] = index.dayofweek
    out["month"] = index.month
    out["dayofyear"] = index.dayofyear
    out["is_weekend"] = index.dayofweek >= SATURDAY
    out["is_holiday"] = day.isin(holidays)

    out["is_prev_holiday"] = (day - ONE_DAY).isin(holidays)
    out["is_after_thanksgiving"] = (day - ONE_DAY).isin(
        _named_actual_dates((cfg.THANKSGIVING,), first, last)
    )
    out["is_dec24"] = _is_month_day(day, (cfg.DEC24,))
    out["is_dec26_31"] = _is_month_day(day, cfg.DEC26_31)
    out["is_major_holiday"] = day.isin(_named_actual_dates(cfg.MAJOR_HOLIDAYS, first, last))
    out[cfg.HOLIDAY_COUNT_COL] = sum(
        (day - k * ONE_DAY).isin(holidays).astype("int64")
        for k in range(1, cfg.HOLIDAY_LOOKBACK_DAYS + 1)
    )
    out = out.astype("int64")

    for prefix, column in {"hour": "hour", "dow": "dayofweek", "doy": "dayofyear"}.items():
        angle = 2 * np.pi * out[column] / cfg.PERIODS[prefix]
        out[f"{prefix}_sin"] = np.sin(angle)
        out[f"{prefix}_cos"] = np.cos(angle)
    return out[cfg.CAL_ALL_COLS]
