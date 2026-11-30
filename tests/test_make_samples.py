"""Test cho make_samples. Giá trị mong đợi được ghi thẳng ở đây, không lấy từ config."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_cfg, make_toy_clean

from config import settings as cfg
from src.calendar_features import make_calendar_features
from src.make_samples import get_target_days, make_windows, to_predictions

HOUR = pd.Timedelta(hours=1)


@pytest.fixture(scope="module")
def target_days(clean):
    """Ngày D thật của ba tập."""
    return get_target_days(clean)


# ---------------------------------------------------------- Ngày D trên dữ liệu thật
def test_number_of_days(target_days):
    counts = {split: len(days) for split, days in target_days.days.items()}
    assert counts == {"train": 5093, "val": 366, "test": 579}


def test_first_and_last_days(target_days):
    edges = {s: (f"{d[0]:%Y-%m-%d}", f"{d[-1]:%Y-%m-%d}") for s, d in target_days.days.items()}
    assert edges == {
        "train": ("2002-01-08", "2015-12-31"),
        "val": ("2016-01-01", "2016-12-31"),
        "test": ("2017-01-01", "2018-08-02"),
    }


def test_splits_do_not_share_days(target_days):
    all_days = [day for days in target_days.days.values() for day in days]
    assert len(all_days) == len(set(all_days)) == 5093 + 366 + 579


def test_excluded_days(target_days):
    excluded = target_days.excluded
    expected = [("train", pd.Timestamp("2010-12-10"), "rò rỉ qua nội suy")] + [
        ("train", day, "Sandy") for day in pd.date_range("2012-10-29", "2012-11-09")
    ]
    assert len(expected) == 13
    assert list(zip(excluded["split"], excluded["day"], excluded["reason"])) == expected
    assert not target_days.days["train"].isin(excluded["day"]).any()
    leak = excluded.loc[excluded["reason"] == "rò rỉ qua nội suy", "detail"].item()
    assert "2010-12-09 23:00:00" in leak and "2010-12-10 00:00:00" in leak


def test_days_around_exclusions_are_kept(target_days):
    train = target_days.days["train"]
    for day in ["2010-12-09", "2010-12-11", "2012-10-28", "2012-11-10"]:
        assert pd.Timestamp(day) in train


# ------------------------------------------------- Quy tắc loại ngày, dữ liệu giả
def toy_setup(**overrides):
    """20 ngày từ 01/01/2020; tập test gồm các ngày 08–20/01, train và val không chứa các ngày này."""
    far = (pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-07"))      # khoảng rỗng
    splits = {"train": far, "val": far, "test": (pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-20"))}
    return make_toy_clean("2020-01-01", 20), make_cfg(**({"SPLITS": splits} | overrides))


def excluded_days(clean, config):
    """Danh sách (ngày, lý do) bị loại."""
    table = get_target_days(clean, config).excluded
    return list(zip(table["day"].dt.strftime("%m-%d"), table["reason"]))


@pytest.mark.parametrize(
    ("first", "last", "leaked"),
    [
        ("2020-01-10 23:00", "2020-01-10 23:00", ["01-11"]),            # giờ bên phải đúng 00:00
        ("2020-01-10 22:00", "2020-01-11 02:00", ["01-11"]),            # dài, qua nửa đêm
        ("2020-01-10 22:00", "2020-01-12 01:00", ["01-11", "01-12"]),   # dài, qua nhiều ngày
        ("2020-01-10 21:00", "2020-01-10 22:00", []),                   # giờ bên phải là 23:00 cùng ngày
        ("2020-01-10 00:00", "2020-01-10 03:00", []),                   # nằm trong ngày D, không thuộc input
    ],
)
def test_leak_rule(first, last, leaked):
    clean, config = toy_setup()
    clean.loc[first:last, "imputed"] = 1
    assert excluded_days(clean, config) == [(day, "rò rỉ qua nội suy") for day in leaked]


def test_leak_rule_with_gap_longer_than_input_window():
    """Đoạn nội suy dài hơn 168 giờ (10/01 22:00 đến 19/01 05:00), giờ bên phải là 19/01 06:00."""
    clean, config = toy_setup()
    clean.loc["2020-01-10 22:00":"2020-01-19 05:00", "imputed"] = 1
    table = get_target_days(clean, config).excluded
    assert list(table["day"]) == list(pd.date_range("2020-01-11", "2020-01-19"))
    # Chi tiết ghi giờ 23:00 ngày D−1, luôn nằm trong input
    for day, detail in zip(table["day"], table["detail"]):
        assert str(day - HOUR) in detail and "2020-01-19 06:00:00" in detail


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_leak_rule_applies_to_every_split(split):
    period = (pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-20"))
    empty = (period[0], period[0] - pd.Timedelta(days=1))
    splits = dict.fromkeys(("train", "val", "test"), empty) | {split: period}
    clean = make_toy_clean("2020-01-01", 20)
    clean.loc["2020-01-10 23:00", "imputed"] = 1
    table = get_target_days(clean, make_cfg(SPLITS=splits)).excluded
    assert list(zip(table["split"], table["day"])) == [(split, pd.Timestamp("2020-01-11"))]


def test_excluded_table_keeps_datetime_type_when_empty():
    clean, config = toy_setup()
    table = get_target_days(clean, config).excluded
    assert table.empty
    assert pd.api.types.is_datetime64_dtype(table["day"])


def test_averaged_hour_is_not_a_leak():
    clean, config = toy_setup()
    clean.loc["2020-01-10 23:00", "imputed"] = 2
    assert excluded_days(clean, config) == []


def test_missing_hour_removes_days_that_need_it():
    clean, config = toy_setup()
    clean = clean.drop(pd.Timestamp("2020-01-10 05:00"))
    days = [f"01-{day}" for day in range(10, 18)]      # ngày 10, và 7 ngày có giờ này trong input
    assert excluded_days(clean, config) == [(day, "thiếu dữ liệu") for day in days]


def test_sandy_rule_only_applies_to_train():
    sandy = {
        "SANDY_START": pd.Timestamp("2020-01-10 00:00"),
        "SANDY_END": pd.Timestamp("2020-01-10 23:00"),
    }
    clean, config = toy_setup(**sandy)
    assert excluded_days(clean, config) == []

    period = (pd.Timestamp("2020-01-08"), pd.Timestamp("2020-01-20"))
    empty = (period[0], period[0] - pd.Timedelta(days=1))
    config = make_cfg(SPLITS={"train": period, "val": empty, "test": empty}, **sandy)
    days = [f"01-{day}" for day in range(10, 18)]
    assert excluded_days(clean, config) == [(day, "Sandy") for day in days]


# ----------------------------------------------------------------- make_windows
def test_first_val_window(clean, target_days):
    windows = make_windows(clean, target_days.days["val"][:1])
    assert windows.input_index.shape == (1, 168)
    assert windows.input_index[0, 0] == np.datetime64("2015-12-25T00:00")
    assert windows.input_index[0, -1] == np.datetime64("2015-12-31T23:00")
    assert windows.target_index[0, 0] == np.datetime64("2016-01-01T00:00")
    assert windows.target_index[0, -1] == np.datetime64("2016-01-01T23:00")


def test_windows_match_clean_file(clean):
    days = pd.DatetimeIndex(["2005-06-15", "2016-03-14", "2012-01-01"])     # không theo thứ tự thời gian
    windows = make_windows(clean, days)
    assert windows.X_raw.shape == windows.input_index.shape == (3, 168)
    assert windows.y.shape == windows.target_index.shape == (3, 24)
    for i, day in enumerate(days):
        x = clean.loc[day - 168 * HOUR : day - HOUR, "PJME_MW"]
        y = clean.loc[day : day + 23 * HOUR, "PJME_MW"]
        assert len(x) == 168 and len(y) == 24
        np.testing.assert_array_equal(windows.X_raw[i], x.to_numpy())
        np.testing.assert_array_equal(windows.y[i], y.to_numpy())
        np.testing.assert_array_equal(windows.input_index[i], x.index.to_numpy())
        np.testing.assert_array_equal(windows.target_index[i], y.index.to_numpy())


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_input_always_ends_at_23h_of_previous_day(clean, target_days, split):
    days = target_days.days[split]
    windows = make_windows(clean, days)
    assert (pd.DatetimeIndex(windows.input_index[:, -1]) == days - HOUR).all()
    assert (windows.input_index.max(axis=1) < windows.target_index.min(axis=1)).all()


def test_calendar_features_can_be_looked_up_by_index(clean):
    """Cách lấy feature lịch theo nhãn vẫn đúng khi các cửa sổ có nhãn lặp lại."""
    windows = make_windows(clean, pd.DatetimeIndex(["2016-12-26", "2016-12-27"]))
    index = pd.DatetimeIndex(windows.input_index.ravel())
    assert index.has_duplicates
    features = make_calendar_features(index)["is_holiday"].to_numpy().reshape(2, 168)
    # Cửa sổ của 26/12 kết thúc bằng 24 giờ ngày 25/12 (ngày lễ thật)
    assert features[0].tolist() == [0] * 144 + [1] * 24
    # Cửa sổ của 27/12 kết thúc bằng 25/12 và 26/12 (nghỉ bù)
    assert features[1].tolist() == [0] * 120 + [1] * 48


def test_make_windows_rejects_bad_days(clean):
    with pytest.raises(ValueError, match="thiếu dữ liệu"):
        make_windows(clean, pd.DatetimeIndex(["2002-01-07"]))      # chỉ có 6 ngày quá khứ
    with pytest.raises(ValueError, match="thiếu dữ liệu"):
        make_windows(clean, pd.DatetimeIndex(["2018-08-03"]))
    with pytest.raises(ValueError, match="00:00"):
        make_windows(clean, pd.DatetimeIndex(["2016-01-01 05:00"]))


# --------------------------------------------------------------- to_predictions
def test_to_predictions(clean):
    windows = make_windows(clean, pd.DatetimeIndex(["2016-01-02", "2016-01-01"]))
    y_pred = np.arange(48).reshape(2, 24) + 30_000
    pred = to_predictions(windows.target_index, y_pred, clean)
    assert list(pred.columns) == ["datetime", "y_true", "y_pred"]
    assert list(pred["datetime"]) == list(pd.date_range("2016-01-01", periods=48, freq="h"))
    np.testing.assert_array_equal(
        pred["y_true"], clean.loc["2016-01-01":"2016-01-02", "PJME_MW"]
    )
    # Ngày 01/01 là hàng thứ hai của y_pred, nên phải đứng trước sau khi sắp theo thời gian
    assert pred["y_pred"].tolist() == list(range(30_024, 30_048)) + list(range(30_000, 30_024))


@pytest.mark.parametrize("shape", [(48,), (2, 23), (24, 2), (2, 24, 1)])
def test_to_predictions_rejects_wrong_shape(clean, shape):
    windows = make_windows(clean, pd.DatetimeIndex(["2016-01-01", "2016-01-02"]))
    with pytest.raises(ValueError, match="shape"):
        to_predictions(windows.target_index, np.zeros(shape), clean)


def test_to_predictions_rejects_unknown_labels(clean):
    labels = pd.date_range(cfg.DATA_END + HOUR, periods=24, freq="h").to_numpy().reshape(1, 24)
    with pytest.raises(ValueError, match="không có trong file sạch"):
        to_predictions(labels, np.full((1, 24), 30_000.0), clean)
