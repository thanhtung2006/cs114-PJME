"""Test cho calendar_features. Giá trị mong đợi được ghi thẳng ở đây, không lấy từ config."""

import numpy as np
import pandas as pd
import pytest

from config import settings
from src.calendar_features import holiday_dates, list_observed_shifts, make_calendar_features
from src.make_samples import get_target_days

RAW_COLS = ["hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday"]
CYCLIC_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
FLAG_COLS = [
    "is_prev_holiday", "is_after_thanksgiving", "is_dec24", "is_dec26_31", "is_major_holiday",
    "n_holidays_prev7",
]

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
    assert list(features.columns) == RAW_COLS + CYCLIC_COLS + FLAG_COLS
    assert (features[RAW_COLS + FLAG_COLS].dtypes == "int64").all()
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


# ----------------------------------------------------------- Cột ngày đặc biệt
@pytest.mark.parametrize(
    ("column", "values"),
    [
        (
            "is_prev_holiday",
            {
                "2016-07-04": 0, "2016-07-05": 1, "2016-07-06": 0,
                "2016-12-25": 0, "2016-12-26": 1, "2016-12-27": 1, "2016-12-28": 0,   # 26/12 cũng là lễ
                "2010-12-31": 0, "2011-01-01": 1, "2011-01-02": 1,                    # 31/12/2010 là nghỉ bù
            },
        ),
        (
            "is_after_thanksgiving",
            {
                "2016-11-24": 0, "2016-11-25": 1, "2016-11-26": 0,
                "2007-11-22": 0, "2007-11-23": 1,      # Tạ ơn sớm nhất có thể (22/11)
                "2002-11-28": 0, "2002-11-29": 1,      # Tạ ơn muộn nhất có thể (28/11)
                "2004-11-12": 0, "2010-11-12": 0,      # thứ Sáu sau lễ Cựu chiến binh
            },
        ),
        (
            "is_dec24",
            {"2016-12-23": 0, "2016-12-24": 1, "2016-12-25": 0, "2004-12-24": 1, "2010-12-24": 1,
             "2016-11-24": 0},
        ),
        (
            "is_dec26_31",
            {"2016-12-25": 0, "2016-12-26": 1, "2016-12-28": 1, "2016-12-31": 1, "2017-01-01": 0,
             "2004-12-31": 1, "2016-10-31": 0},
        ),
        (
            "is_major_holiday",
            {
                "2016-12-25": 1, "2016-12-26": 0, "2004-12-24": 0, "2004-12-25": 1,
                "2010-12-31": 0, "2011-01-01": 1, "2006-01-01": 1, "2006-01-02": 0,
                "2016-11-24": 1, "2016-11-25": 0, "2016-07-04": 0, "2016-11-11": 0,
            },
        ),
        (
            "n_holidays_prev7",
            {
                "2016-07-04": 0, "2016-07-05": 1, "2016-07-11": 1, "2016-07-12": 0,    # không tính ngày D
                "2016-12-26": 1, "2016-12-31": 2, "2017-01-01": 2, "2017-01-02": 2,
                "2011-01-01": 2,                       # 25/12 và 31/12; 24/12 cách D 8 ngày
            },
        ),
    ],
)
def test_flag_values(features, column, values):
    assert {day: features.loc[day, column].unique().tolist() for day in values} == {
        day: [value] for day, value in values.items()
    }


def test_friday_after_veterans_day_follows_a_holiday(features):
    """Suy Lễ Tạ ơn từ "thứ Sáu tháng 11 sau một ngày lễ" sẽ nhầm hai ngày này."""
    for day in ["2004-11-12", "2010-11-12"]:
        assert pd.Timestamp(day).dayofweek == 4
        assert (features.loc[day, "is_prev_holiday"] == 1).all()


@pytest.mark.parametrize(
    ("split", "n_days"),
    [
        ("train", {"is_prev_holiday": 154, "is_after_thanksgiving": 14, "is_dec24": 14,
                   "is_dec26_31": 84, "is_major_holiday": 41, "n_holidays_prev7": 984}),
        ("val", {"is_prev_holiday": 11, "is_after_thanksgiving": 1, "is_dec24": 1,
                 "is_dec26_31": 6, "is_major_holiday": 3, "n_holidays_prev7": 70}),
    ],
)
def test_number_of_flagged_days(clean, features, split, n_days):
    flags = features.loc[get_target_days(clean).days[split], FLAG_COLS]
    assert (flags > 0).sum().to_dict() == n_days
    assert sorted(flags["n_holidays_prev7"].unique()) == [0, 1, 2]
    assert set(np.unique(flags.drop(columns="n_holidays_prev7"))) == {0, 1}


def test_flags_are_constant_within_a_day(features):
    """Nhãn 23:00 vẫn thuộc ngày D, nhãn 00:00 hôm sau thuộc ngày mới."""
    assert (features.groupby(features.index.normalize())[FLAG_COLS].nunique() == 1).all().all()
    assert features.at[pd.Timestamp("2016-12-24 23:00"), "is_dec24"] == 1
    assert features.at[pd.Timestamp("2016-12-25 00:00"), "is_dec24"] == 0


@pytest.mark.parametrize("name", ["THANKSGIVING", "MAJOR_HOLIDAYS"])
def test_unknown_holiday_name_is_rejected(monkeypatch, name):
    """Sai tên lễ phải báo lỗi, không được để cờ luôn bằng 0."""
    wrong = "Không có lễ này"
    monkeypatch.setattr(settings, name, wrong if name == "THANKSGIVING" else (wrong,))
    with pytest.raises(ValueError, match=wrong):
        make_calendar_features(pd.DatetimeIndex(["2016-01-01"]))


# ------------------------- Cột ngày đặc biệt không phụ thuộc phạm vi của index
def assert_same_flags(features, index):
    """Tính riêng cho `index` phải giống khi tính cho cả chuỗi."""
    part = make_calendar_features(index)[FLAG_COLS]
    assert part.index.equals(index)
    np.testing.assert_array_equal(part, features[FLAG_COLS].reindex(index), err_msg=str(index[:2]))


def test_flags_use_holidays_before_the_first_label():
    """Ngày lễ nằm trước dữ liệu (25/12/2001) hoặc trước ngày đầu của index vẫn được tính."""
    first_day = make_calendar_features(pd.date_range("2002-01-01", periods=24, freq="h"))
    assert first_day["n_holidays_prev7"].tolist() == [1] * 24       # 25/12/2001
    assert first_day["is_prev_holiday"].tolist() == [0] * 24
    second_day = make_calendar_features(pd.date_range("2002-01-02", periods=24, freq="h"))
    assert second_day["is_prev_holiday"].tolist() == [1] * 24       # 01/01/2002
    black_friday = make_calendar_features(pd.DatetimeIndex(["2016-11-25 00:00"]))
    assert black_friday[FLAG_COLS].iloc[0].tolist() == [1, 1, 0, 0, 0, 1]


@pytest.mark.parametrize(
    "holiday",
    ["2004-12-24", "2004-12-31", "2005-01-01", "2006-01-02", "2010-11-11", "2010-12-31",
     "2012-11-12", "2016-07-04", "2016-11-24", "2016-12-25", "2016-12-26", "2017-01-02"],
)
def test_flags_do_not_depend_on_first_day(features, holiday):
    """Index bắt đầu từ 0 đến 8 ngày sau ngày lễ; ở ngày thứ 8, lễ này đã ra khỏi cửa sổ 7 ngày."""
    for offset in range(9):
        start = pd.Timestamp(holiday) + pd.Timedelta(days=offset)
        assert_same_flags(features, pd.date_range(start, periods=48, freq="h"))


def test_flags_of_a_single_day_match_full_index(features):
    """Tính riêng từng ngày, nên kết quả cũng không được dùng ngày nào ngoài ngày đó."""
    daily = features[features.index.hour == 0]
    month_day = daily.index.strftime("%m-%d")
    near_new_year = (month_day >= "12-20") | (month_day <= "01-10")
    flagged = (daily[FLAG_COLS] > 0).any(axis=1) & daily.index.year.isin([2004, 2005, 2010, 2011, 2012, 2016])
    days = daily.index[near_new_year | flagged]
    assert len(days) > 600
    for day in days:
        assert_same_flags(features, pd.DatetimeIndex([day]))


def test_flags_do_not_depend_on_last_day(features):
    """Có hay không có các ngày sau D trong index thì cờ của D vẫn như nhau."""
    for last in pd.date_range("2010-12-20", "2011-01-05"):
        assert_same_flags(features, pd.date_range("2010-12-10", last))


def test_flags_with_unsorted_duplicated_and_midday_labels(features):
    """Index như khi lấy feature cho các cửa sổ: lộn thứ tự, lặp lại, bắt đầu giữa ngày."""
    labels = ["2017-01-02 13:00", "2016-12-25 23:00", "2017-01-02 13:00", "2016-07-05 00:00"]
    assert_same_flags(features, pd.DatetimeIndex(labels))
    assert_same_flags(features, pd.date_range("2016-12-27 13:00", periods=30, freq="h"))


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
