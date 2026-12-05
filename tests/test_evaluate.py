"""Test cho evaluate.

Giá trị mong đợi được ghi thẳng ở đây. Không test nào tính metric trên tập test thật:
các test về mở test đều dùng dữ liệu và config giả.
"""

import math
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from conftest import make_cfg, make_toy_clean

from src import evaluate as ev
from src.make_samples import get_target_days, make_windows, to_predictions

HOUR = pd.Timedelta(hours=1)
FINAL = {                                  # đủ cổng test: A và C (từ 05/12/2026, docs bản 25)
    "xgb": {"depth": 6, "loss": "mae"},
    "lstm": {"units": 64, "loss": "mae"},
}
RESULT_COLS = [
    "run_time", "git_commit", "model", "config", "loss", "seed", "n_configs",
    "val_mape", "val_mae", "val_rmse", "test_mape", "test_mae", "test_rmse",
    "test_mape_2017", "train_seconds", "hardware",
]


def toy(first: str, last: str, split: str = "val", **overrides):
    """Bảng sạch, config và bảng dự báo đúng tuyệt đối cho một tập giả từ `first` đến `last`."""
    first, last = pd.Timestamp(first), pd.Timestamp(last)
    n_days = (last - first).days + 1
    clean = make_toy_clean(first - pd.Timedelta(days=7), n_days + 7)
    empty = (first, first - pd.Timedelta(days=1))
    splits = {"train": empty, "val": empty, "test": empty} | {split: (first, last)}
    config = make_cfg(**({"SPLITS": splits} | overrides))
    return clean, config, perfect(clean, config, split)


def perfect(clean, config, split):
    """Bảng dự báo có y_pred = y_true."""
    windows = make_windows(clean, get_target_days(clean, config).days[split])
    return to_predictions(windows.target_index, windows.y, clean)


def pick(metrics, group, value=None):
    """Lấy một dòng của bảng metric."""
    rows = metrics[metrics["group"] == group]
    if value is not None:
        rows = rows[rows["value"] == value]
    assert len(rows) == 1
    return rows.iloc[0]


def at(pred, label):
    """Vị trí của một nhãn thời gian trong bảng dự báo."""
    return pred.index[pred["datetime"] == pd.Timestamp(label)].item()


# --------------------------------------------------------------------- Naive
@pytest.mark.parametrize("split", ["val", "test"])
def test_naive_is_load_168_hours_earlier(clean, split):
    """Chỉ so với tải trễ 168 giờ, không tính sai số."""
    days = get_target_days(clean).days[split]
    naive = ev.seasonal_naive(clean, days)
    assert naive.shape == (len(days), 24)
    lagged = clean["PJME_MW"].shift(168)
    labels = make_windows(clean, days).target_index.ravel()
    np.testing.assert_array_equal(naive.ravel(), lagged.loc[labels].to_numpy())


def test_naive_example(clean):
    naive = ev.seasonal_naive(clean, pd.DatetimeIndex(["2016-01-08"]))
    np.testing.assert_array_equal(naive[0], clean.loc["2016-01-01", "PJME_MW"].to_numpy())


def test_naive_rejects_day_without_history(clean):
    with pytest.raises(ValueError, match="168"):
        ev.seasonal_naive(clean, pd.DatetimeIndex(["2002-01-07"]))


# --------------------------------------------------------------- File dự báo
def test_prediction_file_names(tmp_path):
    config = make_cfg(PREDICTIONS_DIR=tmp_path)
    assert ev.prediction_path("naive", "val", cfg=config) == tmp_path / "naive_val.csv"
    path = ev.prediction_path("xgb-raw", "test", 42, config)
    assert path == tmp_path / "xgb-raw_test_seed42.csv"
    with pytest.raises(ValueError, match="model"):
        ev.prediction_path("xgb_raw", "val", cfg=config)
    with pytest.raises(ValueError, match="split"):
        ev.prediction_path("lstm", "train", cfg=config)


def test_save_and_load_predictions(tmp_path):
    clean, config, pred = toy("2020-01-08", "2020-01-10", PREDICTIONS_DIR=tmp_path)
    pred["y_pred"] += 0.1
    path = ev.save_predictions(pred, "lstm", "val", clean, seed=43, cfg=config)
    assert [p.name for p in tmp_path.iterdir()] == ["lstm_val_seed43.csv"]
    assert b"\r" not in path.read_bytes()
    pd.testing.assert_frame_equal(ev.load_predictions(path), pred, check_exact=True)


def test_save_rejects_bad_predictions_and_keeps_old_file(tmp_path):
    clean, config, pred = toy("2020-01-08", "2020-01-10", PREDICTIONS_DIR=tmp_path)
    old = tmp_path / "lstm_val.csv"
    old.write_bytes(b"old file")
    with pytest.raises(ValueError, match="Thiếu 1 nhãn"):
        ev.save_predictions(pred.iloc[1:], "lstm", "val", clean, cfg=config)
    assert old.read_bytes() == b"old file"


# ---------------------------------------------------------- check_predictions
@pytest.fixture(scope="module")
def val_pred(clean):
    """Bảng dự báo hợp lệ trên val thật."""
    return perfect(clean, make_cfg(), "val")


def set_value(pred, column, value):
    """Sửa một ô trong bảng dự báo."""
    pred.loc[100, column] = value
    return pred


def shift_truth(pred):
    """Lệch y_true 1 giờ."""
    pred["y_true"] = pred["y_true"].shift(1).bfill()
    return pred


def extra_hour(pred):
    """Thêm 1 giờ ngay sau tập val."""
    row = pred.iloc[[-1]].assign(datetime=pred["datetime"].iloc[-1] + HOUR)
    return pd.concat([pred, row], ignore_index=True)


def standardize(pred):
    """Quên inverse-transform: y_pred còn ở thang StandardScaler."""
    pred["y_pred"] = (pred["y_pred"] - pred["y_pred"].mean()) / pred["y_pred"].std()
    return pred


def min_max(pred):
    """Quên inverse-transform: y_pred còn ở thang [0, 1]."""
    pred["y_pred"] = (pred["y_pred"] - pred["y_pred"].min()) / np.ptp(pred["y_pred"])
    return pred


@pytest.mark.parametrize(
    ("break_pred", "message"),
    [
        (lambda p: p.iloc[1:], "Thiếu 1 nhãn .*thừa 0 nhãn"),
        (extra_hour, "Thiếu 0 nhãn .*thừa 1 nhãn"),
        (lambda p: pd.concat([p, p.iloc[[5]]]), "Trùng 1 nhãn"),
        (shift_truth, "y_true khác file sạch"),
        (lambda p: set_value(p, "y_true", p.loc[100, "y_true"] + 0.5), "khác file sạch ở 1 giờ"),
        (lambda p: set_value(p, "y_pred", np.nan), "1 giá trị NaN"),
        (lambda p: set_value(p, "y_true", np.nan), "1 giá trị NaN"),
        (lambda p: set_value(p, "datetime", pd.NaT), "1 giá trị NaN"),
        (lambda p: set_value(p, "y_pred", np.inf), "vô cực"),
        (standardize, "inverse-transform"),
        (min_max, "inverse-transform"),
        (lambda p: set_value(p, "y_pred", 4_999.0), "ở 1 giờ"),
        (lambda p: set_value(p, "y_pred", 100_001.0), "ở 1 giờ"),
        (lambda p: p[["datetime", "y_pred", "y_true"]], "Cột"),
        (lambda p: p.assign(datetime=p["datetime"].astype(str)), "kiểu thời gian"),
    ],
)
def test_check_predictions_detects_errors(clean, val_pred, break_pred, message):
    with pytest.raises(ValueError, match=message):
        ev.check_predictions(break_pred(val_pred.copy()), "val", clean)


def test_check_predictions_accepts_valid_table(clean, val_pred):
    ev.check_predictions(val_pred, "val", clean)
    ev.check_predictions(val_pred.sample(frac=1, random_state=0), "val", clean)   # thứ tự dòng tùy ý
    assert len(val_pred) == 24 * 366


def test_check_predictions_rejects_wrong_split(clean, val_pred):
    with pytest.raises(ValueError, match="Tập test cần 13896"):
        ev.check_predictions(val_pred, "test", clean)
    with pytest.raises(ValueError, match="split"):
        ev.check_predictions(val_pred, "train", clean)


# --------------------------------------------------------- Metric, dữ liệu giả
def test_metric_values():
    """y = 20.000; nửa số giờ sai +1.000, nửa còn lại sai −3.000."""
    clean, config, pred = toy("2020-03-02", "2020-03-03")
    pred["y_pred"] += np.where(np.arange(len(pred)) % 2 == 0, 1_000, -3_000)
    metrics = ev.evaluate(pred, "val", clean, config)
    overall = pick(metrics, "overall", "all")
    assert (overall["n_days"], overall["n_hours"]) == (2, 48)
    assert overall["mape"] == pytest.approx(10.0)                  # (5% + 15%) / 2
    assert overall["mae"] == pytest.approx(2_000)
    assert overall["rmse"] == pytest.approx(math.sqrt(5_000_000))
    # Giờ chẵn sai +1.000 (5%), giờ lẻ sai −3.000 (15%)
    assert pick(metrics, "hour", "0")["mape"] == pytest.approx(5.0)
    assert pick(metrics, "hour", "23")["mae"] == pytest.approx(3_000)
    assert list(metrics.columns) == ["group", "value", "n_days", "n_hours", "mape", "mae", "rmse"]


def test_mape_divides_by_true_value():
    clean, config, _ = toy("2020-03-02", "2020-03-02")
    clean["PJME_MW"] = 40_000.0
    pred = perfect(clean, config, "val").assign(y_pred=20_000.0)
    assert pick(ev.evaluate(pred, "val", clean, config), "overall")["mape"] == pytest.approx(50.0)


@pytest.mark.parametrize("code", [1, 2])
def test_imputed_hours_are_not_scored(code):
    clean, config, _ = toy("2020-03-02", "2020-03-03")
    clean.loc["2020-03-02 05:00", "imputed"] = code
    pred = perfect(clean, config, "val")
    pred["y_pred"] += 1_000
    before = ev.evaluate(pred, "val", clean, config)
    assert pick(before, "overall")["n_hours"] == 47
    assert pick(before, "hour", "5")["n_hours"] == 1

    # Sai rất nhiều ở giờ imputed cũng không làm đổi metric nào
    pred.loc[at(pred, "2020-03-02 05:00"), "y_pred"] = 90_000.0
    pd.testing.assert_frame_equal(ev.evaluate(pred, "val", clean, config), before)


def test_seasons_are_grouped_by_month():
    """Tháng 12/2020 và tháng 1, 2/2021 cùng thuộc DJF; tháng 11 thuộc SON, tháng 3 thuộc MAM."""
    clean, config, pred = toy("2020-11-30", "2021-03-01")
    december = pred["datetime"].dt.month == 12
    pred.loc[december, "y_pred"] += 2_000
    metrics = ev.evaluate(pred, "val", clean, config)
    seasons = metrics[metrics["group"] == "season"].set_index("value")
    assert seasons["n_days"].to_dict() == {"DJF": 31 + 31 + 28, "MAM": 1, "SON": 1}
    assert seasons.at["DJF", "mae"] == pytest.approx(2_000 * 31 / 90)
    assert seasons.at["SON", "mae"] == seasons.at["MAM", "mae"] == 0


def test_holidays_include_actual_and_observed_days():
    """25/12/2016 là Chủ nhật nên cả 25/12 và 26/12 (nghỉ bù) đều là ngày lễ."""
    clean, config, pred = toy("2016-12-20", "2016-12-29")
    is_holiday = pred["datetime"].dt.strftime("%m-%d").isin(["12-25", "12-26"])
    pred.loc[is_holiday, "y_pred"] += 4_000
    metrics = ev.evaluate(pred, "val", clean, config)
    holiday, normal = pick(metrics, "day_type", "holiday"), pick(metrics, "day_type", "normal")
    assert (holiday["n_days"], normal["n_days"]) == (2, 8)
    assert holiday["mape"] == pytest.approx(20.0)
    assert normal["mape"] == 0


# -------------------------------------------------------------- Ngày đặc biệt
SPECIAL_DAYS_2016 = [
    "01-01", "01-02", "01-18", "01-19", "02-15", "02-16", "05-30", "05-31", "07-04", "07-05",
    "09-05", "09-06", "10-10", "10-11", "11-11", "11-12", "11-24", "11-25", "12-24", "12-25",
    "12-26", "12-27", "12-28", "12-29", "12-30", "12-31",
]


@pytest.mark.parametrize(
    ("start", "end", "special"),
    [
        ("2016-07-02", "2016-07-10", ["07-04", "07-05"]),   # 06–10/07 chỉ có n_holidays_prev7 = 1
        ("2016-11-23", "2016-11-27", ["11-24", "11-25"]),   # Lễ Tạ ơn và ngày sau
        ("2019-12-22", "2019-12-24", ["12-24"]),            # chỉ có is_dec24
        ("2019-12-29", "2019-12-31", ["12-29", "12-30", "12-31"]),   # chỉ có is_dec26_31
    ],
)
def test_special_days_are_holidays_or_flagged_days(start, end, special):
    clean, config, pred = toy(start, end)
    is_special = pred["datetime"].dt.strftime("%m-%d").isin(special)
    pred["y_pred"] += np.where(is_special, 4_000, 1_000)
    row = pick(ev.evaluate(pred, "val", clean, config), "special_days", "holiday_or_flag")
    assert (row["n_days"], row["n_hours"]) == (len(special), 24 * len(special))
    assert (row["mape"], row["mae"], row["rmse"]) == pytest.approx((20.0, 4_000, 4_000))


def test_holiday_count_alone_is_not_a_special_day():
    """06–10/07/2016 đều có n_holidays_prev7 = 1 nhưng không là lễ và không có cờ nào bật."""
    clean, config, pred = toy("2016-07-06", "2016-07-10")
    metrics = ev.evaluate(pred, "val", clean, config)
    assert "special_days" not in set(metrics["group"])


def test_special_days_metrics_and_imputed_hours():
    """Ngày 04/07 sai 2.000 MW, ngày 05/07 sai 6.000 MW; giờ imputed không được tính."""
    clean, config, pred = toy("2016-07-03", "2016-07-06")
    day = pred["datetime"].dt.strftime("%m-%d")
    pred["y_pred"] += day.map({"07-03": 0, "07-04": 2_000, "07-05": 6_000, "07-06": 0})
    before = ev.evaluate(pred, "val", clean, config)
    row = pick(before, "special_days")
    assert (row["n_days"], row["n_hours"]) == (2, 48)
    assert row["mape"] == pytest.approx((10 + 30) / 2)
    assert row["mae"] == pytest.approx(4_000)
    assert row["rmse"] == pytest.approx(np.sqrt((2_000**2 + 6_000**2) / 2))

    clean.loc["2016-07-05 00:00":"2016-07-05 11:00", "imputed"] = 1
    row = pick(ev.evaluate(pred, "val", clean, config), "special_days")
    assert row["n_hours"] == 36
    assert row["mae"] == pytest.approx((24 * 2_000 + 12 * 6_000) / 36)


def test_special_days_on_real_val(clean, val_pred):
    """Chỉ dự báo sai ở 26 ngày trong danh sách, nên danh sách phải khớp đúng từng ngày."""
    pred = val_pred.copy()
    is_special = pred["datetime"].dt.strftime("%m-%d").isin(SPECIAL_DAYS_2016)
    pred.loc[is_special, "y_pred"] *= 1.1
    row = pick(ev.evaluate(pred, "val", clean), "special_days", "holiday_or_flag")
    assert (row["n_days"], row["n_hours"]) == (26, 624) == (len(SPECIAL_DAYS_2016), is_special.sum())
    assert row["mape"] == pytest.approx(10.0)


# --------------------------------------------------------------- Ngày cao điểm
def peak_setup(n_days, peaks):
    """Tập giả từ 01/03/2021; `peaks` là {ngày thứ mấy (từ 0): tải lúc 12:00}."""
    first = pd.Timestamp("2021-03-01")
    clean, config, _ = toy(first, first + pd.Timedelta(days=n_days - 1))
    for day, load in peaks.items():
        clean.loc[first + pd.Timedelta(days=day, hours=12), "PJME_MW"] = load
    return first, clean, config


def peak_row(clean, config, error_days):
    """Dòng metric ngày cao điểm, khi chỉ dự báo sai 1.000 MW ở các ngày `error_days`."""
    pred = perfect(clean, config, "val")
    pred.loc[pred["datetime"].dt.normalize().isin(error_days), "y_pred"] += 1_000
    return pick(ev.evaluate(pred, "val", clean, config), "peak_days", "top_5pct")


@pytest.mark.parametrize(("n_days", "n_peak"), [(1, 1), (19, 1), (20, 1), (21, 2), (40, 2), (41, 3)])
def test_number_of_peak_days_is_rounded_up(n_days, n_peak):
    _, clean, config = peak_setup(n_days, {})
    row = peak_row(clean, config, [])
    assert (row["n_days"], row["n_hours"]) == (n_peak, 24 * n_peak)


def test_peak_days_use_all_24_hours_of_highest_days():
    first, clean, config = peak_setup(21, {4: 50_000.0, 9: 60_000.0, 15: 40_000.0})
    chosen = [first + pd.Timedelta(days=4), first + pd.Timedelta(days=9)]
    row = peak_row(clean, config, chosen)
    assert row["n_hours"] == 48
    assert row["mae"] == pytest.approx(1_000)          # cả 48 giờ đều thuộc hai ngày đã chọn


def test_peak_day_tie_takes_earlier_day():
    first, clean, config = peak_setup(20, {12: 50_000.0, 7: 50_000.0})
    assert peak_row(clean, config, [first + pd.Timedelta(days=7)])["mae"] == pytest.approx(1_000)
    assert peak_row(clean, config, [first + pd.Timedelta(days=12)])["mae"] == 0


def test_peak_day_ignores_imputed_hours():
    """Ngày 3 có đỉnh cao nhất nhưng ở giờ imputed, nên ngày 8 mới là ngày cao điểm."""
    first, clean, config = peak_setup(20, {3: 60_000.0, 8: 50_000.0})
    clean.loc[first + pd.Timedelta(days=3, hours=12), "imputed"] = 2
    assert peak_row(clean, config, [first + pd.Timedelta(days=8)])["mae"] == pytest.approx(1_000)

    # Giờ imputed nằm trong ngày cao điểm thì không được tính
    clean.loc[first + pd.Timedelta(days=8, hours=1), "imputed"] = 1
    assert peak_row(clean, config, [])["n_hours"] == 23


# ------------------------------------------------------------- Metric, val thật
def test_groups_on_real_val(clean, val_pred):
    metrics = ev.evaluate(val_pred, "val", clean)
    assert (metrics[["mape", "mae", "rmse"]] == 0).all().all()     # dự báo đúng tuyệt đối
    assert "year" not in set(metrics["group"])
    overall = pick(metrics, "overall")
    assert (overall["n_days"], overall["n_hours"]) == (366, 8_782)  # bỏ 2 giờ imputed
    assert pick(metrics, "hour", "1")["n_hours"] == 365             # 06/11/2016 01:00
    assert pick(metrics, "hour", "2")["n_hours"] == 365             # 13/03/2016 02:00
    assert pick(metrics, "day_type", "holiday")["n_days"] == 11
    assert pick(metrics, "day_type", "normal")["n_days"] == 355
    assert pick(metrics, "peak_days")["n_days"] == 19
    assert pick(metrics, "special_days")["n_days"] == 26
    assert len(metrics) == 33                                       # 32 dòng cũ và special_days
    for group, n_rows in {"hour": 24, "season": 4, "day_type": 2}.items():
        rows = metrics[metrics["group"] == group]
        assert len(rows) == n_rows
        assert rows["n_hours"].sum() == 8_782


# ------------------------------------------------------------------- Chặn test
@pytest.fixture
def no_metrics(monkeypatch):
    """Báo lỗi ngay nếu có chỗ nào tính metric."""

    def fail(*args, **kwargs):
        pytest.fail("Đã tính metric dù test đang bị chặn.")

    monkeypatch.setattr(ev, "_compute_metrics", fail)


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"model": "xgb"}, {"allow_test": True}, {"model": "xgb", "allow_test": 1}],
)
def test_test_is_locked_without_explicit_arguments(no_metrics, kwargs):
    clean, config, pred = toy("2017-03-01", "2017-03-02", "test", FINAL_MODELS=FINAL)
    with pytest.raises(ev.LockedTestError, match="allow_test"):
        ev.evaluate(pred, "test", clean, config, **kwargs)


@pytest.mark.parametrize("missing", ["xgb", "lstm"])
@pytest.mark.parametrize("model", ["naive", "xgb", "lstm"])
def test_test_is_locked_until_all_models_are_final(no_metrics, missing, model):
    final = {name: config for name, config in FINAL.items() if name != missing}
    clean, config, pred = toy("2017-03-01", "2017-03-02", "test", FINAL_MODELS=final)
    with pytest.raises(ev.LockedTestError, match=missing):
        ev.evaluate(pred, "test", clean, config, model=model, allow_test=True)


@pytest.mark.parametrize("model", ["naive", "xgb", "lstm"])
def test_test_opens_with_only_xgb_and_lstm(model):
    """B (xgb-raw) không thuộc cổng test: chốt A và C là đủ."""
    assert "xgb-raw" not in FINAL
    clean, config, pred = toy("2017-03-01", "2017-03-02", "test", FINAL_MODELS=FINAL)
    metrics = ev.evaluate(pred, "test", clean, config, model=model, allow_test=True)
    assert pick(metrics, "overall")["mape"] == 0


def test_test_of_xgb_raw_stays_locked_without_its_own_final(no_metrics):
    """Cổng đã mở cho A và C, nhưng B chưa có trong FINAL_MODELS nên vẫn không xem được test của B."""
    clean, config, pred = toy("2017-03-01", "2017-03-02", "test", FINAL_MODELS=FINAL)
    with pytest.raises(ev.LockedTestError, match="xgb-raw"):
        ev.evaluate(pred, "test", clean, config, model="xgb-raw", allow_test=True)


def test_real_test_is_locked_by_default(clean, no_metrics):
    """Trên test thật: chỉ kiểm tra là bị chặn, không tính metric."""
    pred = perfect(clean, make_cfg(), "test")
    with pytest.raises(ev.LockedTestError):
        ev.evaluate(pred, "test", clean)


def test_val_is_not_locked():
    clean, config, pred = toy("2020-03-02", "2020-03-03", FINAL_MODELS={})
    assert pick(ev.evaluate(pred, "val", clean, config), "overall")["mape"] == 0


@pytest.mark.parametrize("model", ["naive", "xgb", "lstm"])
def test_unlocked_test_reports_year_2017(model):
    clean, config, pred = toy("2017-12-30", "2018-01-02", "test", FINAL_MODELS=FINAL)
    pred.loc[pred["datetime"].dt.year == 2018, "y_pred"] += 2_000
    metrics = ev.evaluate(pred, "test", clean, config, model=model, allow_test=True)
    year = pick(metrics, "year", "2017")
    assert (year["n_days"], year["mape"]) == (2, 0)
    assert pick(metrics, "overall")["mape"] == pytest.approx(5.0)


# ------------------------------------------------------------------ log_result
def metrics_table(mape, with_year=False):
    """Bảng metric tối thiểu."""
    rows = [("overall", "all", 1, 24, mape, 100.0, 200.0)]
    if with_year:
        rows.append(("year", "2017", 1, 24, mape + 1, 300.0, 400.0))
    return pd.DataFrame(rows, columns=["group", "value", "n_days", "n_hours", "mape", "mae", "rmse"])


def log(results_dir, model="lstm", config=None, val=None, **kwargs):
    """Gọi log_result với các tham số mặc định; có thể thay qua kwargs."""
    defaults = {
        "loss": "mae", "seed": 42, "n_configs": 5, "train_seconds": 12.5, "hardware": "Kaggle, T4",
        "cfg": make_cfg(FINAL_MODELS=FINAL),
    }
    config = {"units": 64, "loss": "mae"} if config is None else config
    val = metrics_table(4.0) if val is None else val
    return ev.log_result(model, config, val, results_dir=results_dir, **(defaults | kwargs))


def test_log_result_writes_exact_columns(tmp_path):
    log(tmp_path, config={"units": np.int64(64), "loss": "mae", "dropout": 0.1})
    lines = (tmp_path / "lstm.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == ",".join(RESULT_COLS)
    assert len(lines) == 2

    row = pd.read_csv(tmp_path / "lstm.csv").iloc[0]
    assert list(row.index) == RESULT_COLS
    assert row["config"] == '{"dropout": 0.1, "loss": "mae", "units": 64}'   # key được sắp thứ tự
    assert (row["val_mape"], row["val_mae"], row["val_rmse"]) == (4.0, 100.0, 200.0)
    assert (row["seed"], row["n_configs"], row["train_seconds"]) == (42, 5, 12.5)
    assert (row["model"], row["loss"], row["hardware"]) == ("lstm", "mae", "Kaggle, T4")
    assert row[["test_mape", "test_mae", "test_rmse", "test_mape_2017"]].isna().all()
    assert pd.Timestamp(row["run_time"]).utcoffset() == pd.Timedelta(0)
    assert row["git_commit"]


def test_log_result_appends_without_changing_old_rows(tmp_path):
    log(tmp_path)
    path = tmp_path / "lstm.csv"
    first = path.read_bytes()
    path.write_bytes(first.rstrip(b"\n"))             # mô phỏng file mất dấu xuống dòng cuối
    log(tmp_path, seed=43)
    assert path.read_bytes().startswith(first)
    assert pd.read_csv(path)["seed"].tolist() == [42, 43]


def test_log_result_writes_one_file_per_model(tmp_path):
    log(tmp_path, model="lstm")
    log(tmp_path, model="xgb-raw")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lstm.csv", "xgb-raw.csv"]


def test_log_result_rejects_wrong_header(tmp_path):
    path = tmp_path / "lstm.csv"
    swapped = ",".join([RESULT_COLS[1], RESULT_COLS[0], *RESULT_COLS[2:]]) + "\n"
    path.write_text(swapped, encoding="utf-8")
    with pytest.raises(ValueError, match="RESULT_COLS"):
        log(tmp_path)
    assert path.read_text(encoding="utf-8") == swapped


def test_log_result_rejects_unknown_model_and_swapped_tables(tmp_path):
    with pytest.raises(ValueError, match="model"):
        log(tmp_path, model="lstm2")
    with pytest.raises(ValueError, match="nhầm"):
        log(tmp_path, val=metrics_table(4.0, with_year=True))
    with pytest.raises(ValueError, match="year"):
        log(tmp_path, test_metrics=metrics_table(5.0))
    assert list(tmp_path.iterdir()) == []


def test_log_result_with_test_metrics(tmp_path):
    test_metrics = metrics_table(5.0, with_year=True)
    log(tmp_path, test_metrics=test_metrics)
    log(tmp_path, model="naive", config={}, loss=None, seed=None, test_metrics=test_metrics)
    for name in ("lstm", "naive"):
        row = pd.read_csv(tmp_path / f"{name}.csv").iloc[0]
        test_values = row[["test_mape", "test_mae", "test_rmse", "test_mape_2017"]]
        assert test_values.tolist() == [5.0, 100.0, 200.0, 6.0]


def test_log_result_blocks_test_metrics_when_not_final(tmp_path):
    test_metrics = metrics_table(5.0, with_year=True)
    with pytest.raises(ev.LockedTestError, match="khác cấu hình"):
        log(tmp_path, config={"units": 128, "loss": "mae"}, test_metrics=test_metrics)
    with pytest.raises(ev.LockedTestError, match="khác cấu hình"):      # khác loss đã chốt
        log(tmp_path, config={"units": 64, "loss": "mse"}, loss="mse", test_metrics=test_metrics)
    with pytest.raises(ev.LockedTestError, match="chưa chốt"):
        log(tmp_path, test_metrics=test_metrics, cfg=make_cfg(FINAL_MODELS={"lstm": FINAL["lstm"]}))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("config", [{"units": 64}, {"units": 64, "loss": "mse"}])
def test_log_result_requires_matching_loss_in_config(tmp_path, config):
    with pytest.raises(ValueError, match="loss"):
        log(tmp_path, config=config, loss="mae")
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------ Gộp các file kết quả
def test_load_all_results(tmp_path):
    assert list(ev.load_all_results(tmp_path).columns) == RESULT_COLS      # chưa có file nào
    log(tmp_path, model="lstm", seed=42)
    log(tmp_path, model="lstm", seed=43)
    log(tmp_path, model="xgb", seed=None)
    crlf = tmp_path / "lstm.csv"
    crlf.write_bytes(crlf.read_bytes().replace(b"\n", b"\r\n"))            # như khi git đổi kiểu xuống dòng

    table = ev.load_all_results(tmp_path)
    assert list(table.columns) == RESULT_COLS
    assert table["model"].tolist() == ["xgb", "lstm", "lstm"]              # theo thứ tự MODEL_NAMES
    assert table["seed"].tolist()[1:] == [42, 43]
    assert table["hardware"].tolist() == ["Kaggle, T4"] * 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lstm.csv", "xgb.csv"]   # không ghi thêm file


def test_load_all_results_rejects_row_in_wrong_file(tmp_path):
    log(tmp_path, model="lstm")
    (tmp_path / "lstm.csv").rename(tmp_path / "xgb.csv")
    with pytest.raises(ValueError, match="xgb.csv"):
        ev.load_all_results(tmp_path)


# ------------------------------------------------------------------- Git commit
@pytest.fixture
def git_repo(tmp_path):
    """Một repo git tạm có 1 commit."""
    if shutil.which("git") is None:
        pytest.skip("Máy không có git.")
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "code.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "results" / "lstm.csv").write_text("a\n", encoding="utf-8")
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    for args in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-q", "-m", "first"]):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    return repo


def test_git_commit_and_dirty_flag(git_repo):
    config = make_cfg(ROOT=git_repo)
    commit = ev.get_git_commit(config, env={"PJME_GIT_COMMIT": "from-env"})
    assert len(commit) == 40 and "-dirty" not in commit

    (git_repo / "results" / "lstm.csv").write_text("a\nb\n", encoding="utf-8")
    (git_repo / "predictions").mkdir()
    (git_repo / "predictions" / "naive_val.csv").write_text("a\n", encoding="utf-8")
    assert ev.get_git_commit(config, env={}) == commit               # không tính results/, predictions/

    (git_repo / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert ev.get_git_commit(config, env={}) == f"{commit}-dirty"


def test_git_commit_without_git(monkeypatch):
    monkeypatch.setattr(ev, "_run_git", lambda args, cfg: None)
    assert ev.get_git_commit(env={"PJME_GIT_COMMIT": "abc123"}) == "abc123"
    with pytest.warns(UserWarning, match="PJME_GIT_COMMIT"):
        assert ev.get_git_commit(env={}) == "unknown"


def test_run_git_outside_repo_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert ev._run_git(["rev-parse", "HEAD"], make_cfg(ROOT=tmp_path)) is None
