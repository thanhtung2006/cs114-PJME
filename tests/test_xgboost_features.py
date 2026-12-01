"""Test feature và biến đổi target của model A. Giá trị mong đợi được tra thẳng trong file sạch."""

import inspect
import itertools

import numpy as np
import pandas as pd
import pytest

from config import settings as cfg
from config import xgb_settings as xcfg
from src.calendar_features import make_calendar_features
from src.make_samples import get_target_days, make_windows
from src.pipelines import xgboost_features as xf

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
ALL_FEATURES = [name for names in xcfg.FEATURE_GROUPS.values() for name in names]
LOAD_FEATURES = xcfg.FEATURE_GROUPS["lag"] + xcfg.FEATURE_GROUPS["d1_stats"] + xcfg.FEATURE_GROUPS["trend"]

# Ngày đầu train, ngày sau khi đổi giờ (input có giờ nội suy), ngày sau Lễ Tạ ơn,
# Giáng sinh, ngày đầu và ngày cuối val
DAYS = pd.DatetimeIndex(
    ["2002-01-08", "2007-03-12", "2010-11-26", "2011-12-25", "2016-01-01", "2016-12-31"]
)


@pytest.fixture(scope="module")
def windows(clean):
    return make_windows(clean, DAYS)


@pytest.fixture(scope="module")
def features(windows):
    return xf.build_features(windows.X_raw, windows.target_index, ALL_FEATURES)


def expected_load_features(load: pd.Series, day: pd.Timestamp, hour: int) -> dict:
    """Tính từng feature bằng cách tra theo nhãn thời gian, không dùng X_raw."""
    t = day + hour * HOUR
    previous = load[day - DAY : day - HOUR]                 # 24 giờ của ngày D−1
    before = load[day - 7 * DAY : day - DAY - HOUR]         # 144 giờ, từ D−7 đến D−2
    assert (len(previous), len(before)) == (24, 144)
    return {
        "lag_24": load[t - 24 * HOUR],
        "lag_48": load[t - 48 * HOUR],
        "lag_168": load[t - 168 * HOUR],
        "same_hour_mean_7d": np.mean([load[t - 24 * k * HOUR] for k in range(1, 8)]),
        "load_d1_h_minus1": load[day - DAY + (hour - 1) * HOUR],
        "load_d1_h_plus1": load[day - DAY + (hour + 1) * HOUR] if hour < 23 else np.nan,
        "mean_d1": previous.mean(),
        "max_d1": previous.max(),
        "min_d1": previous.min(),
        "last_23h": load[day - HOUR],
        "peak_hour_d1": previous.idxmax().hour,
        "range_d1": previous.max() - previous.min(),
        "trend_d1_vs_prev6": previous.mean()
        / np.mean([load[day - k * DAY : day - (k - 1) * DAY - HOUR].mean() for k in range(2, 8)]),
        "diff_24_168": load[t - 24 * HOUR] - load[t - 168 * HOUR],
    }


# ---------------------------------------------------------------- Giá trị feature
def test_load_features_match_direct_lookup(clean, features):
    assert set(expected_load_features(clean["PJME_MW"], DAYS[0], 0)) == set(LOAD_FEATURES)
    for (i, day), hour in itertools.product(enumerate(DAYS), range(24)):
        expected = expected_load_features(clean["PJME_MW"], day, hour)
        actual = features.iloc[24 * i + hour]
        for name, value in expected.items():
            # nan_ok: NaN chỉ khớp với NaN
            expected_value = pytest.approx(value, rel=1e-12, abs=1e-9, nan_ok=True)
            assert actual[name] == expected_value, (name, day, hour)


def test_hour_before_at_midnight_is_23h_of_day_2(clean, windows, features):
    """Biên h = 0: giờ h−1 là 23:00 ngày D−2 (X[143]), không phải giờ của ngày D−1."""
    actual = features["load_d1_h_minus1"].to_numpy().reshape(len(DAYS), 24)[:, 0]
    np.testing.assert_array_equal(actual, windows.X_raw[:, 143])
    labels = DAYS - DAY - HOUR
    assert (labels.hour == 23).all() and (labels.normalize() == DAYS - 2 * DAY).all()
    np.testing.assert_array_equal(actual, clean.loc[labels, "PJME_MW"])


def test_hour_after_at_23h_is_missing(clean):
    """Biên h = 23: giờ h+1 thuộc ngày D nên luôn là NaN. Kiểm tra trên mọi ngày train và val."""
    days = get_target_days(clean).days
    for split in ("train", "val"):
        w = make_windows(clean, days[split])
        table = xf.build_features(w.X_raw, w.target_index, ALL_FEATURES)
        hour_after = table["load_d1_h_plus1"].to_numpy().reshape(-1, 24)
        assert np.isnan(hour_after[:, 23]).all()
        np.testing.assert_array_equal(hour_after[:, :23], w.X_raw[:, 145:168])
        others = table.drop(columns="load_d1_h_plus1").to_numpy(dtype="float64")
        assert np.isfinite(others).all()                # không feature nào khác có NaN


def test_calendar_features_match_shared_module(features):
    labels = pd.DatetimeIndex([day + hour * HOUR for day in DAYS for hour in range(24)])
    expected = make_calendar_features(labels)
    for name in cfg.XGB_CAL_COLS + cfg.CAL_FLAG_COLS:
        np.testing.assert_array_equal(features[name], expected[name])
    by_day = features[cfg.CAL_FLAG_COLS].to_numpy().reshape(len(DAYS), 24, -1)
    assert (by_day == by_day[:, :1]).all()                  # cờ giống nhau ở cả 24 giờ
    assert features["is_after_thanksgiving"].iloc[2 * 24] == 1      # 26/11/2010
    assert features["is_major_holiday"].iloc[3 * 24] == 1           # 25/12/2011


def test_position_in_window():
    """X[j] = j, nên mỗi lag cho biết chính xác vị trí đã lấy."""
    load = xf.make_load_features(np.arange(168.0)[None, :])
    hours = np.arange(24)
    np.testing.assert_array_equal(load["lag_24"][0], 144 + hours)
    np.testing.assert_array_equal(load["lag_48"][0], 120 + hours)
    np.testing.assert_array_equal(load["lag_168"][0], hours)
    np.testing.assert_array_equal(load["same_hour_mean_7d"][0], 72 + hours)
    np.testing.assert_array_equal(load["diff_24_168"][0], np.full(24, 144))
    np.testing.assert_array_equal(load["load_d1_h_minus1"][0], 143 + hours)
    np.testing.assert_array_equal(load["load_d1_h_plus1"][0], [*range(145, 168), np.nan])
    values = {"last_23h": 167, "max_d1": 167, "min_d1": 144, "mean_d1": 155.5}
    values |= {"peak_hour_d1": 23, "range_d1": 23}
    values["trend_d1_vs_prev6"] = 155.5 / 71.5
    for name, value in values.items():
        np.testing.assert_allclose(load[name], np.full((1, 24), value), rtol=1e-12)
    assert set(load) == set(LOAD_FEATURES)


def test_peak_hour_only_looks_at_previous_day_and_takes_first_tie():
    X_raw = np.full((1, 168), 100.0)
    X_raw[0, 143] = 999                                  # 23:00 ngày D−2, không được tính
    X_raw[0, [144 + 8, 144 + 18]] = 200                  # hai giờ của ngày D−1 bằng nhau
    load = xf.make_load_features(X_raw)
    np.testing.assert_array_equal(load["peak_hour_d1"], np.full((1, 24), 8))
    np.testing.assert_array_equal(load["range_d1"], np.full((1, 24), 100))


# ------------------------------------------------------------------------ Rò rỉ
@pytest.mark.parametrize("day", DAYS)
def test_changing_day_d_and_later_does_not_change_features(clean, day):
    changed = clean.copy()
    later = changed.index >= day
    noise = np.random.default_rng(0).uniform(1.2, 2.0, later.sum())
    changed.loc[later, "PJME_MW"] = changed.loc[later, "PJME_MW"] * noise
    before = make_windows(clean, pd.DatetimeIndex([day]))
    after = make_windows(changed, pd.DatetimeIndex([day]))
    assert (before.y != after.y).all()                      # dữ liệu của ngày D thật sự đã đổi

    tables = [xf.build_features(w.X_raw, w.target_index, ALL_FEATURES) for w in (before, after)]
    pd.testing.assert_frame_equal(*tables, check_exact=True)
    np.testing.assert_array_equal(
        xf.mean_previous_day(before.X_raw), xf.mean_previous_day(after.X_raw)
    )


def test_changing_last_hour_before_d_changes_features(clean):
    """Kiểm tra ngược: test trên phải phát hiện được nếu feature có dùng giờ bị đổi."""
    day = DAYS[-1]
    changed = clean.copy()
    changed.loc[day - HOUR, "PJME_MW"] += 1_000
    before, after = (make_windows(table, pd.DatetimeIndex([day])) for table in (clean, changed))
    old, new = (xf.make_load_features(w.X_raw) for w in (before, after))
    assert (new["last_23h"] - old["last_23h"] == pytest.approx(1_000))
    assert (new["mean_d1"] != old["mean_d1"]).all()
    assert new["lag_24"][0, 23] != old["lag_24"][0, 23]
    np.testing.assert_array_equal(new["lag_168"], old["lag_168"])


def test_functions_do_not_receive_targets_or_clean_data():
    for function in (xf.build_features, xf.make_load_features, xf.mean_previous_day):
        assert not {"y", "clean"} & set(inspect.signature(function).parameters)


def test_train_and_val_tables_have_expected_shape(clean):
    days = get_target_days(clean).days
    for split, n_days in {"train": 5093, "val": 366}.items():
        w = make_windows(clean, days[split])
        table = xf.build_features(w.X_raw, w.target_index, xcfg.BASE_FEATURES)
        assert table.shape == (24 * n_days, 14)
        assert np.isfinite(table.to_numpy(dtype="float64")).all()


# --------------------------------------------------------------------- Chọn cột
def test_feature_groups_and_order():
    assert xcfg.BASE_FEATURES == [
        "lag_24", "lag_48", "lag_168", "same_hour_mean_7d",
        "mean_d1", "max_d1", "min_d1", "last_23h",
        "hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday",
    ]
    # Đúng 3 ứng viên cho #6–7, không nằm trong bộ mốc và các bước ablation
    assert xcfg.OBSERVED_CANDIDATES == (
        ("load_d1_h_minus1", "load_d1_h_plus1"), ("peak_hour_d1",), ("range_d1",),
    )
    candidates = {name for candidate in xcfg.OBSERVED_CANDIDATES for name in candidate}
    assert not candidates & set(xcfg.BASE_FEATURES)
    assert all(not candidates & set(step.get("add", [])) for step in xcfg.ABLATION_STEPS)
    assert ALL_FEATURES == [
        "lag_24", "lag_48", "lag_168", "same_hour_mean_7d", "load_d1_h_minus1", "load_d1_h_plus1",
        "mean_d1", "max_d1", "min_d1", "last_23h", "peak_hour_d1", "range_d1",
        "hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday",
        "is_prev_holiday", "is_after_thanksgiving", "is_dec24", "is_dec26_31",
        "is_major_holiday", "n_holidays_prev7", "trend_d1_vs_prev6", "diff_24_168",
    ]
    assert len(ALL_FEATURES) == len(set(ALL_FEATURES))
    assert not {"imputed", "lag_364"} & set(ALL_FEATURES)


def test_build_features_keeps_requested_order(windows):
    names = ["hour", "lag_48", "is_dec24"]
    table = xf.build_features(windows.X_raw, windows.target_index, names)
    assert list(table.columns) == names
    assert list(table["hour"]) == list(range(24)) * len(DAYS)


@pytest.mark.parametrize("names", [[], ["imputed"], ["lag_364"], ["hour_sin"], ["lag_24", "lag_24"]])
def test_build_features_rejects_bad_names(windows, names):
    with pytest.raises(ValueError, match="Danh sách feature"):
        xf.build_features(windows.X_raw, windows.target_index, names)


def test_build_features_rejects_bad_shapes(windows):
    with pytest.raises(ValueError, match="target_index"):
        xf.build_features(windows.X_raw, windows.target_index[:-1], ["hour"])
    with pytest.raises(ValueError, match="X_raw"):
        xf.make_load_features(windows.X_raw[:, 1:])


# ----------------------------------------------------------------------- Target
@pytest.mark.parametrize("target", xcfg.TARGETS)
def test_target_round_trip(windows, target):
    values = xf.transform_target(windows.y, windows.X_raw, target)
    restored = xf.restore_target(values, windows.X_raw, target)
    np.testing.assert_allclose(restored, windows.y, rtol=1e-12)


def test_ratio_target_uses_mean_of_previous_day(clean, windows):
    values = xf.transform_target(windows.y, windows.X_raw, "y_over_m1")
    for i, day in enumerate(DAYS):
        mean = clean.loc[day - DAY : day - HOUR, "PJME_MW"].mean()
        np.testing.assert_allclose(values[i], windows.y[i] / mean, rtol=1e-12)
    np.testing.assert_array_equal(xf.transform_target(windows.y, windows.X_raw, "y"), windows.y)


def test_unknown_target_is_rejected(windows):
    for function in (xf.transform_target, xf.restore_target):
        with pytest.raises(ValueError, match="target"):
            function(windows.y, windows.X_raw, "log_y")
