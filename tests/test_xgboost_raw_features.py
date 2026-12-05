"""Test feature thô của model B (mục 5B). Giá trị mong đợi được tra thẳng trong file sạch."""

import hashlib
import inspect

import numpy as np
import pandas as pd
import pytest

from config import settings as cfg
from config import xgb_raw_settings as rcfg
from config import xgb_settings as xcfg
from src.calendar_features import make_calendar_features
from src.make_samples import get_target_days, make_windows
from src.pipelines import xgboost_features as xf
from src.pipelines import xgboost_raw_features as rf

HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)

# Ngày đầu train (D−7 là Năm mới), ngày sau khi đổi giờ (input có giờ nội suy), ngày sau Lễ Tạ ơn,
# Giáng sinh, ngày đầu val (input nằm trong train, D−7 là Giáng sinh) và ngày cuối val
DAYS = pd.DatetimeIndex(
    ["2002-01-08", "2007-03-12", "2010-11-26", "2011-12-25", "2016-01-01", "2016-12-31"]
)
# SHA-256 của "\n".join(FEATURES): danh sách 180 cột được cố định, đổi bất kỳ cột nào thì test báo lỗi
FEATURES_SHA256 = "877cfe4bebefe6e9e7d64979ab1539f0184d39b2e122d20655cf021f6526603d"


@pytest.fixture(scope="module")
def windows(clean):
    return make_windows(clean, DAYS)


@pytest.fixture(scope="module")
def features(windows):
    return rf.build_raw_features(windows.X_raw, windows.target_index)


@pytest.fixture(scope="module")
def all_days(clean):
    """Mọi ngày D của train và val (không tạo cửa sổ cho test)."""
    days = get_target_days(clean).days
    return days["train"].append(days["val"])


# ------------------------------------------------------------- Danh sách cột
def test_feature_list_is_fixed():
    assert rcfg.FEATURE_SET == "xgb-raw-v1"
    assert len(rcfg.FEATURES) == 180 == len(set(rcfg.FEATURES))
    assert hashlib.sha256("\n".join(rcfg.FEATURES).encode()).hexdigest() == FEATURES_SHA256
    assert rcfg.FEATURES[:2] == ["load_d7_h00", "load_d7_h01"]
    assert rcfg.FEATURES[166:168] == ["load_d1_h22", "load_d1_h23"]
    assert rcfg.FEATURES[168:] == [
        "hour", "dayofweek", "dayofyear", "is_weekend", "is_holiday",
        "is_holiday_d1", "is_holiday_d2", "is_holiday_d3", "is_holiday_d4",
        "is_holiday_d5", "is_holiday_d6", "is_holiday_d7",
    ]
    assert rcfg.FEATURES == rcfg.LOAD_COLS + rcfg.CAL_COLS + rcfg.PAST_HOLIDAY_COLS


def test_load_column_names_follow_window_position():
    """Cột thứ j của LOAD_COLS là load_d{k}_h{g} với j = 24·(7−k) + g, đúng như X_raw."""
    assert len(rcfg.LOAD_COLS) == cfg.LOOKBACK
    for j, name in enumerate(rcfg.LOAD_COLS):
        k, g = 7 - j // 24, j % 24
        assert name == f"load_d{k}_h{g:02d}"


def test_no_handcrafted_or_forbidden_columns():
    a_only = {
        name for group in ("lag", "d1_stats", "trend", "flags") for name in xcfg.FEATURE_GROUPS[group]
    }
    forbidden = a_only | set(cfg.CAL_FLAG_COLS) | set(cfg.CAL_CYCLIC_COLS) | {"month", "imputed", "lag_364"}
    assert not forbidden & set(rcfg.FEATURES)


def test_feature_groups_cover_every_column_once():
    groups = rcfg.FEATURE_GROUPS
    assert list(groups) == ["load_d1", "load_d2_d7", "calendar", "past_holidays"]
    assert {name: len(cols) for name, cols in groups.items()} == {
        "load_d1": 24, "load_d2_d7": 144, "calendar": 5, "past_holidays": 7,
    }
    assert groups["load_d1"] == [f"load_d1_h{g:02d}" for g in range(24)]
    names = [col for cols in groups.values() for col in cols]
    assert sorted(names) == sorted(rcfg.FEATURES) and len(names) == len(set(names))


# --------------------------------------------------------- Cột lịch theo C
def test_calendar_cols_follow_c():
    assert set(rcfg.C_SEQ_COLS) <= set(cfg.LSTM_CAL_COLS)         # C không có cờ trong X_seq
    assert set(rcfg.C_DAY_COLS) <= set(cfg.LSTM_CAL_COLS + cfg.CAL_FLAG_COLS)
    assert rcfg.raw_calendar_cols(rcfg.C_SEQ_COLS + rcfg.C_DAY_COLS) == rcfg.CAL_COLS
    assert rcfg.CAL_COLS == ["hour", "dayofweek", "dayofyear", "is_weekend", "is_holiday"]
    assert not set(rcfg.CAL_COLS) & set(cfg.CAL_FLAG_COLS)        # C không dùng cột ngày đặc biệt
    assert "month" not in rcfg.CAL_COLS


def test_raw_calendar_cols_mapping():
    assert rcfg.raw_calendar_cols([]) == ["hour"]                  # luôn có giờ đích
    assert rcfg.raw_calendar_cols(["doy_cos", "dow_sin"]) == ["hour", "dayofweek", "dayofyear"]
    # Nếu C dùng cột ngày đặc biệt thì B dùng đúng cột đó, đặt sau các cột thô
    assert rcfg.raw_calendar_cols(["is_dec24", "is_holiday", "n_holidays_prev7"]) == [
        "hour", "is_holiday", "is_dec24", "n_holidays_prev7",
    ]
    assert set(rcfg.C_TO_RAW) == set(cfg.LSTM_CAL_COLS + cfg.CAL_FLAG_COLS)
    with pytest.raises(ValueError, match="bảng đổi"):
        rcfg.raw_calendar_cols(["month"])


def test_calendar_cols_match_final_lstm():
    """Chờ đối chiếu khi gộp lstm: khi đã có FINAL_MODELS["lstm"], cột lịch phải khớp."""
    final = cfg.FINAL_MODELS.get("lstm")
    if final is None:
        pytest.skip("FINAL_MODELS chưa có lstm (chờ gộp nhánh lstm).")
    assert list(final["seq_cols"]) == list(rcfg.C_SEQ_COLS)
    assert list(final["day_cols"]) == list(rcfg.C_DAY_COLS)


# ---------------------------------------------------------------- Giá trị
def test_load_columns_match_direct_lookup(clean, features):
    """load_d{k}_h{g} = tải lúc g giờ ngày D−k, tra theo nhãn thời gian; giống nhau ở cả 24 dòng."""
    load = clean["PJME_MW"]
    for i, day in enumerate(DAYS):
        rows = features.iloc[24 * i : 24 * (i + 1)]
        for col in rcfg.LOAD_COLS:
            k, g = int(col[6]), int(col[-2:])
            assert (rows[col] == load[day - k * DAY + g * HOUR]).all(), (day, col)


def test_position_in_window():
    """X[j] = j, nên mỗi cột cho biết chính xác vị trí đã lấy trong X_raw."""
    day = pd.Timestamp("2016-03-01")
    target_index = pd.date_range(day, periods=24, freq="h").to_numpy()[None, :]
    table = rf.build_raw_features(np.arange(168.0)[None, :], target_index)
    np.testing.assert_array_equal(table[rcfg.LOAD_COLS].to_numpy(), np.tile(np.arange(168.0), (24, 1)))
    row = table.iloc[0]
    assert (row["load_d7_h00"], row["load_d1_h00"], row["load_d1_h23"]) == (0, 144, 167)


def test_calendar_matches_shared_module_and_a(windows, features):
    labels = pd.DatetimeIndex(windows.target_index.ravel())
    expected = make_calendar_features(labels)
    a_table = xf.build_features(windows.X_raw, windows.target_index, rcfg.CAL_COLS)
    for name in rcfg.CAL_COLS:
        np.testing.assert_array_equal(features[name], expected[name])
        np.testing.assert_array_equal(features[name], a_table[name])     # khớp A ở cột dùng chung
    assert list(features["hour"]) == list(range(24)) * len(DAYS)


def test_past_holidays_match_shared_module(all_days):
    """Cờ D−k = is_holiday của ngày D−k; D−1 trùng is_prev_holiday; tổng trùng n_holidays_prev7."""
    flags = rf.past_holidays(all_days)
    assert list(flags.columns) == rcfg.PAST_HOLIDAY_COLS
    for k, col in enumerate(rcfg.PAST_HOLIDAY_COLS, start=1):
        expected = make_calendar_features(all_days - k * DAY)["is_holiday"].to_numpy()
        np.testing.assert_array_equal(flags[col].to_numpy(), expected)
    on_day = make_calendar_features(all_days)
    np.testing.assert_array_equal(flags["is_holiday_d1"], on_day["is_prev_holiday"])
    np.testing.assert_array_equal(flags.sum(axis=1), on_day[cfg.HOLIDAY_COUNT_COL])
    assert flags.to_numpy().any(axis=0).all()                     # cột nào cũng có ngày bật


def test_past_holidays_in_table(features):
    by_day = features[rcfg.PAST_HOLIDAY_COLS].to_numpy().reshape(len(DAYS), 24, -1)
    assert (by_day == by_day[:, :1]).all()                         # giống nhau ở cả 24 giờ
    flags = pd.DataFrame(by_day[:, 0], index=DAYS, columns=rcfg.PAST_HOLIDAY_COLS)
    assert flags.loc["2002-01-08", "is_holiday_d7"] == 1           # 01/01/2002, Năm mới
    assert flags.loc["2010-11-26", "is_holiday_d1"] == 1           # 25/11/2010, Lễ Tạ ơn
    assert flags.loc["2016-01-01", "is_holiday_d7"] == 1           # 25/12/2015, Giáng sinh
    assert flags.loc["2016-01-01", "is_holiday_d1"] == 0           # 31/12/2015 không phải lễ
    assert flags.loc["2011-12-25", "is_holiday_d1"] == 0           # 24/12/2011 không phải lễ


# ------------------------------------------------------------------------ Rò rỉ
@pytest.mark.parametrize("day", DAYS)
def test_changing_day_d_and_later_does_not_change_features(clean, day):
    changed = clean.copy()
    later = changed.index >= day
    noise = np.random.default_rng(0).uniform(1.2, 2.0, later.sum())
    changed.loc[later, "PJME_MW"] = changed.loc[later, "PJME_MW"] * noise
    before = make_windows(clean, pd.DatetimeIndex([day]))
    after = make_windows(changed, pd.DatetimeIndex([day]))
    assert (before.y != after.y).all()                             # dữ liệu của ngày D thật sự đã đổi

    tables = [rf.build_raw_features(w.X_raw, w.target_index) for w in (before, after)]
    pd.testing.assert_frame_equal(*tables, check_exact=True)


def test_changing_last_hour_before_d_changes_only_that_column(clean):
    """Kiểm tra ngược: test trên phải phát hiện được nếu feature có dùng giờ bị đổi."""
    day = DAYS[-1]
    changed = clean.copy()
    changed.loc[day - HOUR, "PJME_MW"] += 1_000
    before, after = (make_windows(table, pd.DatetimeIndex([day])) for table in (clean, changed))
    old, new = (rf.build_raw_features(w.X_raw, w.target_index) for w in (before, after))
    diff = (new.astype("float64") - old.astype("float64")).abs().sum()
    assert list(diff[diff > 0].index) == ["load_d1_h23"]
    assert (new["load_d1_h23"] - old["load_d1_h23"] == 1_000).all()


def test_functions_do_not_receive_targets_or_clean_data():
    for function in (rf.build_raw_features, rf.past_holidays, rf.make_raw_features):
        assert not {"y", "clean"} & set(inspect.signature(function).parameters)


def test_train_and_val_tables_have_expected_shape(clean):
    days = get_target_days(clean).days
    for split, n_days in {"train": 5093, "val": 366}.items():
        w = make_windows(clean, days[split])
        table = rf.build_raw_features(w.X_raw, w.target_index)
        assert table.shape == (24 * n_days, 180)
        assert list(table.columns) == rcfg.FEATURES
        assert np.isfinite(table.to_numpy(dtype="float64")).all()
        np.testing.assert_array_equal(table[rcfg.LOAD_COLS].to_numpy()[::24], w.X_raw)


# ------------------------------------------------------------------ Kiểm tra input
def test_rejects_bad_inputs(windows):
    with pytest.raises(ValueError, match="X_raw"):
        rf.build_raw_features(windows.X_raw[:, 1:], windows.target_index)
    with pytest.raises(ValueError, match="target_index"):
        rf.build_raw_features(windows.X_raw, windows.target_index[:-1])
    shifted = (pd.DatetimeIndex(windows.target_index.ravel()) + HOUR).to_numpy().reshape(-1, 24)
    with pytest.raises(ValueError, match="00:00"):
        rf.build_raw_features(windows.X_raw, shifted)


# ---------------------------------------------------------- Hàm truyền cho fit_model
def test_make_raw_features_follows_trial(windows, features):
    trial = {"features": rcfg.FEATURE_SET, "cal_cols": list(rcfg.CAL_COLS), "target": "y"}
    table = rf.make_raw_features(windows.X_raw, windows.target_index, trial)
    pd.testing.assert_frame_equal(table, features)


@pytest.mark.parametrize(
    "change",
    [
        {"features": "xgb-raw-v2"},
        {"features": list(rcfg.FEATURES)},
        {"cal_cols": ["hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday"]},
        {"cal_cols": list(reversed(rcfg.CAL_COLS))},
    ],
)
def test_make_raw_features_rejects_other_column_sets(windows, change):
    trial = {"features": rcfg.FEATURE_SET, "cal_cols": list(rcfg.CAL_COLS), "target": "y", **change}
    with pytest.raises(ValueError, match="xgb-raw-v1"):
        rf.make_raw_features(windows.X_raw, windows.target_index, trial)
