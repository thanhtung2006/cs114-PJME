"""Test cho calendar_features. Giá trị mong đợi được ghi thẳng ở đây, không lấy từ config."""

import numpy as np
import pandas as pd
import pytest

from src.calendar_features import holiday_dates, list_observed_shifts, make_calendar_features

RAW_COLS = ["hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday"]
CYCLIC_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]

# (ngày lễ thật, ngày nghỉ bù) trong phạm vi dữ liệu
OBSERVED_SHIFTS = [
    ("2004-07-04", "2004-07-05"), ("2004-12-25", "2004-12-24"), ("2005-01-01", "2004-12-31"),
    ("2005-12-25", "2005-12-26"), ("2006-01-01", "2006-01-02"), ("2006-11-11", "2006-11-10"),
    ("2007-11-11", "2007-11-12"), ("2009-07-04", "2009-07-03"), ("2010-07-04", "2010-07-05"),
    ("2010-12-25", "2010-12-24"), ("2011-01-01", "2010-12-31"), ("2011-12-25", "2011-12-26"),
    ("2012-01-01", "2012-01-02"), ("2012-11-11", "2012-11-12"), ("2015-07-04", "2015-07-03"),
    ("2016-12-25", "2016-12-26"), ("2017-01-01", "2017-01-02"), ("2017-11-11", "2017-11-10"),
]


@pytest.fixture(scope="module")
def features(clean) -> pd.DataFrame:
    """Feature lịch trên toàn bộ chuỗi sạch."""
    return make_calendar_features(clean.index)


def holiday_flags(day: str) -> list[int]:
    """is_holiday của 24 giờ trong một ngày."""
    index = pd.date_range(day, periods=24, freq="h")
    return make_calendar_features(index)["is_holiday"].tolist()


# ------------------------------------------------------------------ Các cột
def test_exact_column_names(features, clean):
    assert list(features.columns) == RAW_COLS + CYCLIC_COLS
    assert features.index.equals(clean.index)
    assert not features.isna().any().any()


def test_cyclic_columns_in_range(features):
    cyclic = features[CYCLIC_COLS].to_numpy()
    assert cyclic.min() >= -1
    assert cyclic.max() <= 1


@pytest.mark.parametrize("prefix", ["hour", "dow", "doy"])
def test_sin_cos_on_unit_circle(features, prefix):
    radius = features[f"{prefix}_sin"] ** 2 + features[f"{prefix}_cos"] ** 2
    np.testing.assert_allclose(radius, 1)


def test_cyclic_periods():
    """Chu kỳ: giờ 24, thứ 7, ngày trong năm 365,25."""
    row = make_calendar_features(pd.DatetimeIndex(["2016-12-31 06:00"])).iloc[0]
    assert row["dayofyear"] == 366            # năm nhuận
    assert row["dayofweek"] == 5              # thứ Bảy
    for prefix, value, period in [("hour", 6, 24), ("dow", 5, 7), ("doy", 366, 365.25)]:
        angle = 2 * np.pi * value / period
        assert row[f"{prefix}_sin"] == pytest.approx(np.sin(angle))
        assert row[f"{prefix}_cos"] == pytest.approx(np.cos(angle))


def test_dayofweek_and_weekend():
    week = make_calendar_features(pd.date_range("2016-07-04", periods=7, freq="D"))
    assert week["dayofweek"].tolist() == [0, 1, 2, 3, 4, 5, 6]      # 04/07/2016 là thứ Hai
    assert week["is_weekend"].tolist() == [0, 0, 0, 0, 0, 1, 1]


# ------------------------------------------------------------------ Ngày lễ
def test_label_shift_christmas_2015(clean, features):
    """Nhãn gốc 26/12/2015 00:00 là giờ cuối của Giáng sinh; quên trừ 1 giờ thì sai."""
    label = pd.Timestamp("2015-12-26 00:00") - pd.Timedelta(hours=1)
    assert label == pd.Timestamp("2015-12-25 23:00")
    assert label in clean.index
    assert features.at[label, "is_holiday"] == 1
    # Giờ ngay sau đó, theo nhãn đã trừ 1 giờ, không còn là ngày lễ
    assert features.at[pd.Timestamp("2015-12-26 00:00"), "is_holiday"] == 0


def test_preprocess_moves_label_into_christmas_2015(clean, raw):
    """Giá trị ở nhãn gốc 26/12/2015 00:00 phải nằm ở 25/12/2015 23:00 trong bảng sạch."""
    raw_value = raw.loc[raw["Datetime"] == "2015-12-26 00:00", "PJME_MW"].item()
    assert clean.at[pd.Timestamp("2015-12-25 23:00"), "PJME_MW"] == raw_value


def test_actual_and_observed_christmas_2016():
    assert holiday_flags("2016-12-25") == [1] * 24      # ngày lễ thật, Chủ nhật
    assert holiday_flags("2016-12-26") == [1] * 24      # ngày nghỉ bù
    assert holiday_flags("2016-12-24") == [0] * 24
    assert holiday_flags("2016-12-27") == [0] * 24


def test_independence_day_2016():
    assert holiday_flags("2016-07-04") == [1] * 24
    assert holiday_flags("2016-07-05") == [0] * 24


def test_observed_shifts_in_data_range(clean):
    table = list_observed_shifts(clean.index[0], clean.index[-1])
    expected = [(pd.Timestamp(a), pd.Timestamp(o)) for a, o in OBSERVED_SHIFTS]
    assert len(expected) == 18
    assert list(zip(table["actual"], table["observed"])) == expected


@pytest.mark.parametrize(("actual", "observed"), OBSERVED_SHIFTS)
def test_both_days_are_holidays(features, actual, observed):
    assert (features.loc[actual, "is_holiday"] == 1).all()
    assert (features.loc[observed, "is_holiday"] == 1).all()


def test_holiday_does_not_depend_on_query_range(features):
    """Tính cho riêng một ngày phải giống khi tính cho cả chuỗi, kể cả ở ranh giới năm."""
    daily = features["is_holiday"].resample("D").first()
    month_day = daily.index.strftime("%m-%d")
    near_new_year = (month_day >= "12-20") | (month_day <= "01-05")
    for day, flag in daily[near_new_year | (daily == 1)].items():
        assert (len(holiday_dates(day, day)) == 1) == bool(flag), day


def test_juneteenth_is_not_holiday_before_2021():
    assert holiday_flags("2015-06-19") == [0] * 24


# ------------------------------------------------------------ Đầu vào sai
@pytest.mark.parametrize(
    ("index", "error"),
    [
        (["2016-01-01"], TypeError),
        (pd.DatetimeIndex([]), ValueError),
        (pd.DatetimeIndex(["2016-01-01", pd.NaT]), ValueError),
        (pd.DatetimeIndex(["2016-01-01"], tz="UTC"), ValueError),
    ],
)
def test_invalid_index_is_rejected(index, error):
    with pytest.raises(error):
        make_calendar_features(index)
