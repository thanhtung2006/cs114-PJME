"""Test cho config: mốc ngày, danh sách cột và cách chọn đường dẫn."""

from pathlib import Path

import pandas as pd
import pytest

from config import settings as cfg
from src.calendar_features import make_calendar_features

ONE_DAY = pd.Timedelta(days=1)


# ----------------------------------------------------------- Mốc ngày, seed
def test_split_dates():
    assert cfg.TRAIN_START == pd.Timestamp("2002-01-08")
    assert cfg.TRAIN_END == pd.Timestamp("2015-12-31")
    assert (cfg.VAL_START, cfg.VAL_END) == (pd.Timestamp("2016-01-01"), pd.Timestamp("2016-12-31"))
    assert (cfg.TEST_START, cfg.TEST_END) == (pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-02"))


def test_splits_are_contiguous_and_do_not_overlap():
    assert cfg.TRAIN_START < cfg.TRAIN_END
    assert cfg.VAL_START - cfg.TRAIN_END == ONE_DAY
    assert cfg.TEST_START - cfg.VAL_END == ONE_DAY
    assert cfg.TEST_END == cfg.DATA_END.normalize()


def test_sandy_and_problem_constants():
    assert cfg.SANDY_START == pd.Timestamp("2012-10-29 00:00")
    assert cfg.SANDY_END == pd.Timestamp("2012-11-02 23:00")
    assert cfg.TRAIN_START < cfg.SANDY_START < cfg.SANDY_END < cfg.TRAIN_END
    assert (cfg.LOOKBACK, cfg.HORIZON) == (168, 24)
    assert cfg.SEED == 42
    assert cfg.FINAL_SEEDS == (42, 43, 44)


def test_sandy_criteria_only_use_train_years():
    years = cfg.SANDY_AUDIT["ref_years"] + cfg.SANDY_AUDIT["sensitivity_years"]
    assert max(years) <= cfg.TRAIN_END.year
    assert not {2011, 2012} & set(years)


# ----------------------------------------------------------------- Cột lịch
def test_feature_columns():
    assert cfg.XGB_CAL_COLS == [
        "hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday",
    ]
    assert cfg.LSTM_CAL_COLS == [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
        "is_weekend", "is_holiday",
    ]
    assert cfg.PERIODS == {"hour": 24, "dow": 7, "doy": 365.25}


def test_flag_columns():
    assert cfg.CAL_FLAG_COLS == [
        "is_prev_holiday", "is_after_thanksgiving", "is_dec24", "is_dec26_31",
        "is_major_holiday", "n_holidays_prev7",
    ]
    assert cfg.CAL_ALL_COLS[-6:] == cfg.CAL_FLAG_COLS and len(cfg.CAL_ALL_COLS) == 18
    assert cfg.HOLIDAY_LOOKBACK_DAYS == 7
    # Nhóm ngày đặc biệt: ngày lễ và 5 cờ, không có cột số ngày lễ
    assert cfg.SPECIAL_DAY_COLS == [
        "is_holiday", "is_prev_holiday", "is_after_thanksgiving", "is_dec24", "is_dec26_31",
        "is_major_holiday",
    ]


def test_config_columns_match_calendar_features():
    columns = list(make_calendar_features(pd.DatetimeIndex(["2016-01-01"])).columns)
    assert columns == cfg.CAL_ALL_COLS
    assert set(cfg.XGB_CAL_COLS) <= set(columns)
    assert set(cfg.LSTM_CAL_COLS) <= set(columns)


def test_imputed_is_not_a_feature():
    for columns in (cfg.CAL_ALL_COLS, cfg.XGB_CAL_COLS, cfg.LSTM_CAL_COLS):
        assert "imputed" not in columns


# ------------------------------------------------- Dự báo, kết quả, chặn test
def test_splits_and_models():
    assert cfg.SPLITS == {
        "train": (pd.Timestamp("2002-01-08"), pd.Timestamp("2015-12-31")),
        "val": (pd.Timestamp("2016-01-01"), pd.Timestamp("2016-12-31")),
        "test": (pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-02")),
    }
    assert cfg.EVAL_SPLITS == ("val", "test")
    assert cfg.MODEL_NAMES == ("naive", "xgb", "xgb-raw", "lstm")
    assert not any("_" in name for name in cfg.MODEL_NAMES)   # "_" chỉ dùng để ngăn các phần tên file


def test_evaluation_constants():
    assert cfg.PRED_COLS == ["datetime", "y_true", "y_pred"]
    assert cfg.PRED_MW_RANGE == (5_000, 100_000)
    assert cfg.REPORT_YEAR == 2017
    assert cfg.PEAK_DAY_FRACTION == 0.05
    assert cfg.SEASONS["DJF"] == (12, 1, 2)
    months = [month for group in cfg.SEASONS.values() for month in group]
    assert sorted(months) == list(range(1, 13))


def test_result_columns():
    assert cfg.RESULT_COLS == [
        "run_time", "git_commit", "model", "config", "loss", "seed", "n_configs",
        "val_mape", "val_mae", "val_rmse",
        "test_mape", "test_mae", "test_rmse", "test_mape_2017",
        "train_seconds", "hardware",
    ]


def test_gate_requires_xgb_and_lstm():
    """Từ 05/12/2026 (docs bản 25), B không đưa vào so sánh cuối nên không thuộc cổng test."""
    assert set(cfg.TEST_GATE_MODELS) == {"xgb", "lstm"}
    assert set(cfg.FINAL_MODELS) <= set(cfg.TEST_GATE_MODELS)   # B không được thêm vào FINAL_MODELS


# ----------------------------------------------------- Đường dẫn local/Kaggle
def make_file(path: Path) -> Path:
    """Tạo một file rỗng cùng các thư mục cha."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_raw_path_priority(tmp_path):
    repo, kaggle = tmp_path / "repo", tmp_path / "input"
    in_kaggle = make_file(kaggle / "a" / "b" / "PJME_hourly.csv")
    assert cfg.find_raw_csv(repo, kaggle, env={}) == in_kaggle

    in_repo = make_file(repo / "data" / "01-raw" / "PJME_hourly.csv")
    assert cfg.find_raw_csv(repo, kaggle, env={}) == in_repo

    env = {"PJME_RAW_CSV": str(tmp_path / "custom.csv")}
    assert cfg.find_raw_csv(repo, kaggle, env) == tmp_path / "custom.csv"


def test_raw_path_on_local_without_file(tmp_path):
    """Máy local thiếu file thì trả về vị trí chuẩn; load_raw sẽ báo lỗi kèm hướng dẫn."""
    path = cfg.find_raw_csv(tmp_path, tmp_path / "no_kaggle", env={})
    assert path == tmp_path / "data" / "01-raw" / "PJME_hourly.csv"


@pytest.mark.parametrize("folders", [[], ["a", "b"]])
def test_raw_path_on_kaggle_needs_exactly_one_file(tmp_path, folders):
    kaggle = tmp_path / "input"
    kaggle.mkdir()
    for folder in folders:
        make_file(kaggle / folder / "PJME_hourly.csv")
    with pytest.raises(FileNotFoundError, match="PJME_RAW_CSV"):
        cfg.find_raw_csv(tmp_path / "repo", kaggle, env={})


def test_output_root_priority(tmp_path):
    kaggle, working = tmp_path / "input", tmp_path / "working"
    local_repo, kaggle_repo = tmp_path / "repo", kaggle / "pjme-repo"
    assert cfg.find_output_root(local_repo, kaggle, working, env={}) == local_repo
    assert cfg.find_output_root(kaggle_repo, kaggle, working, env={}) == working / "PJME"
    env = {"PJME_OUTPUT_ROOT": str(tmp_path / "out")}
    assert cfg.find_output_root(kaggle_repo, kaggle, working, env) == tmp_path / "out"
