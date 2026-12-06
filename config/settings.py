"""Cấu hình chung: đường dẫn, mốc ngày, seed, danh sách cột.

Mọi mốc thời gian đều theo nhãn ĐÃ TRỪ 1 GIỜ (nhãn giờ bắt đầu), trừ khi ghi khác.
Chi tiết và lý do: docs/ke-hoach-thuc-nghiem.md.
"""

import os
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- Đường dẫn
ROOT = Path(__file__).resolve().parents[1]
KAGGLE_INPUT = Path("/kaggle/input")       # chỉ đọc
KAGGLE_WORKING = Path("/kaggle/working")
RAW_FILENAME = "PJME_hourly.csv"
ENV_RAW_CSV = "PJME_RAW_CSV"
ENV_OUTPUT_ROOT = "PJME_OUTPUT_ROOT"
ENV_GIT_COMMIT = "PJME_GIT_COMMIT"       # dùng khi không đọc được git (ví dụ trên Kaggle)


def find_raw_csv(
    root: Path = ROOT,
    kaggle_input: Path = KAGGLE_INPUT,
    env: Mapping[str, str] = os.environ,
) -> Path:
    """Tìm file gốc: biến môi trường, rồi trong repo, rồi trong input của Kaggle."""
    if env.get(ENV_RAW_CSV):
        return Path(env[ENV_RAW_CSV])
    in_repo = root / "data" / "01-raw" / RAW_FILENAME
    if in_repo.exists() or not kaggle_input.exists():
        return in_repo
    found = sorted(kaggle_input.rglob(RAW_FILENAME))
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(
        f"Tìm thấy {len(found)} file {RAW_FILENAME} trong {kaggle_input}, cần đúng 1. "
        f"Hãy đặt biến môi trường {ENV_RAW_CSV} trước khi import config."
    )


def find_output_root(
    root: Path = ROOT,
    kaggle_input: Path = KAGGLE_INPUT,
    kaggle_working: Path = KAGGLE_WORKING,
    env: Mapping[str, str] = os.environ,
) -> Path:
    """Chọn thư mục ghi kết quả; input của Kaggle chỉ đọc nên chuyển sang /kaggle/working."""
    if env.get(ENV_OUTPUT_ROOT):
        return Path(env[ENV_OUTPUT_ROOT])
    if root.is_relative_to(kaggle_input):
        return kaggle_working / "PJME"
    return root


RAW_CSV = find_raw_csv()
OUTPUT_ROOT = find_output_root()
CLEAN_CSV = OUTPUT_ROOT / "data" / "02-preprocessed" / "PJME_clean.csv"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
RESULTS_DIR = OUTPUT_ROOT / "results"      # mỗi model một file <model>.csv
FIGURES_DIR = RESULTS_DIR / "figures"

# ------------------------------------------------------------ Dữ liệu (4.1)
RAW_TIME_COL = "Datetime"                  # nhãn gốc, kiểu hour-ending
RAW_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
TIME_COL = "datetime"                      # nhãn đã trừ 1 giờ trong file sạch
LOAD_COL = "PJME_MW"
LABEL_SHIFT_HOURS = 1
FREQ = "h"

# Cột mô tả nguồn gốc giá trị, KHÔNG dùng làm feature
IMPUTED_COL = "imputed"
IMPUTED_ORIGINAL = 0                       # giá trị gốc
IMPUTED_INTERPOLATED = 1                   # mốc thiếu, nội suy tuyến tính
IMPUTED_AVERAGED = 2                       # mốc trùng, gộp trung bình
CLEAN_COLS = [LOAD_COL, IMPUTED_COL]       # index của file sạch là TIME_COL

DATA_START = pd.Timestamp("2002-01-01 00:00")
DATA_END = pd.Timestamp("2018-08-02 23:00")

# Kết quả kỳ vọng của preprocess (đã xác nhận trong notebook 00)
EXPECTED = {
    "raw_sha256": "4eb2b16d42bf07ec41ab55cb842191594cb69452725a6d3c0991658a628fde84",
    "n_raw_rows": 145_366,
    "n_duplicates": 4,
    "n_missing": 30,
    "n_hours": 145_392,
    "n_days": 6_058,
    "first": DATA_START,
    "last": DATA_END,
}

# ------------------------------------------------- Bài toán và split (4.2, 4.3)
LOOKBACK = 168                             # giờ, kết thúc lúc 23:00 ngày D−1
HORIZON = 24                               # giờ của ngày D

# Các mốc split là NGÀY D. Khi cắt chuỗi theo giờ phải lấy đến 23:00 của ngày đó.
TRAIN_START = DATA_START + pd.Timedelta(hours=LOOKBACK)   # ngày đầu có đủ 7 ngày quá khứ
TRAIN_END = pd.Timestamp("2015-12-31")
VAL_START = pd.Timestamp("2016-01-01")
VAL_END = pd.Timestamp("2016-12-31")
TEST_START = pd.Timestamp("2017-01-01")
TEST_END = pd.Timestamp("2018-08-02")
SPLITS = {
    "train": (TRAIN_START, TRAIN_END),
    "val": (VAL_START, VAL_END),
    "test": (TEST_START, TEST_END),
}
EVAL_SPLITS = ("val", "test")              # các tập có file dự báo

# Giai đoạn bão Sandy, tính cả hai đầu. Không sửa giá trị, chỉ dùng để loại mẫu train.
SANDY_START = pd.Timestamp("2012-10-29 00:00")
SANDY_END = pd.Timestamp("2012-11-02 23:00")

# ---------------------------------------------------------------- Seed (4.5)
SEED = 42                                  # khi tune
FINAL_SEEDS = (42, 43, 44)                 # cấu hình cuối của LSTM

# ----------------------------------------------------------- Cột lịch (4.3)
CAL_RAW_COLS = ["hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday"]
CAL_CYCLIC_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
# Cột ngày đặc biệt: chỉ cần lịch của ngày D và các ngày trước đó. Model chọn theo tên nếu dùng.
HOLIDAY_COUNT_COL = "n_holidays_prev7"     # số nguyên, không scale
CAL_FLAG_COLS = [
    "is_prev_holiday", "is_after_thanksgiving", "is_dec24", "is_dec26_31", "is_major_holiday",
    HOLIDAY_COUNT_COL,
]
CAL_ALL_COLS = CAL_RAW_COLS + CAL_CYCLIC_COLS + CAL_FLAG_COLS
XGB_CAL_COLS = list(CAL_RAW_COLS)          # model A: dạng thô (B dùng danh sách riêng trong xgb_raw_settings.py)
LSTM_CAL_COLS = CAL_CYCLIC_COLS + ["is_weekend", "is_holiday"]
PERIODS = {"hour": 24, "dow": 7, "doy": 365.25}

HOLIDAY_LOOKBACK_DAYS = LOOKBACK // HORIZON   # số ngày trước D được đếm ngày lễ
THANKSGIVING = "Thanksgiving Day"          # tên lễ trong USFederalHolidayCalendar
MAJOR_HOLIDAYS = ("New Year's Day", THANKSGIVING, "Christmas Day")   # chỉ tính ngày lễ thật
DEC24 = (12, 24)                           # (tháng, ngày)
DEC26_31 = tuple((12, day) for day in range(26, 32))

# ------------------------------------------------ Dự báo và đánh giá (4.4)
MODEL_NAMES = ("naive", "xgb", "xgb-raw", "lstm")   # baseline, A, B, C
PRED_COLS = ["datetime", "y_true", "y_pred"]
Y_TRUE_TOL_MW = 1e-6
PRED_MW_RANGE = (5_000, 100_000)           # chọn theo train (14.544–62.009 MW), không theo test
REPORT_YEAR = 2017                         # năm đủ 12 tháng trong tập test
SEASONS = {                                # gom theo tháng, không theo năm
    "DJF": (12, 1, 2),
    "MAM": (3, 4, 5),
    "JJA": (6, 7, 8),
    "SON": (9, 10, 11),
}
PEAK_DAY_FRACTION = 0.05                   # số ngày cao điểm = ceil(tỷ lệ x số ngày)
# Ngày thuộc nhóm "special_days" nếu ít nhất một cột bằng 1; không dùng cột số ngày lễ
SPECIAL_DAY_COLS = ["is_holiday"] + [col for col in CAL_FLAG_COLS if col != HOLIDAY_COUNT_COL]

# ------------------------------------------------ Kết quả và chặn test (4.5)
RESULT_COLS = [
    "run_time", "git_commit", "model", "config", "loss", "seed", "n_configs",
    "val_mape", "val_mae", "val_rmse",
    "test_mape", "test_mae", "test_rmse", "test_mape_2017",
    "train_seconds", "hardware",
]

# Phải chốt HẾT các model này thì mới được đánh giá trên test. Từ 05/12/2026 (docs bản 25) chỉ còn
# A và C: B (xgb-raw) không đưa vào so sánh cuối. Model ngoài danh sách vẫn phải có trong FINAL_MODELS.
TEST_GATE_MODELS = ("xgb", "lstm")
# Cấu hình đã chốt: {tên model: dict mọi tham số đã tune, kể cả "loss", không gồm seed}.
# Chốt model nào thì thêm model đó rồi commit. Không sửa sau khi đã xem test.
FINAL_MODELS = {
    # Model A, cấu hình #19, chốt ngày 01/12/2026. Giống hệt cột config trong results/xgb.csv
    "xgb": {
        "features": [
            "lag_24", "lag_48", "lag_168", "same_hour_mean_7d",
            "mean_d1", "max_d1", "min_d1", "last_23h",
            "hour", "dayofweek", "month", "dayofyear", "is_weekend", "is_holiday",
            "is_prev_holiday", "is_after_thanksgiving", "is_dec24", "is_dec26_31",
            "is_major_holiday", "n_holidays_prev7",
        ],
        "target": "y",
        "loss": "reg:absoluteerror",
        "learning_rate": 0.02,
        "max_depth": 4,
        "min_child_weight": 20,
        "subsample": 1.0,
        "colsample_bytree": 0.8,
        "reg_lambda": 5.0,
        "gamma": 0.0,
        "reg_alpha": 0.0,
        "tree_method": "hist",
        "max_bin": 256,
        "device": "cpu",
        "nthread": 8,
        "max_trees": 10000,
        "early_stopping_rounds": 200,
    },
    # Model C, cấu hình #14, chọn ngày 03/12/2026. Giống hệt cột config trong results/lstm.csv
    "lstm": {
        "units": 64,
        "n_layers": 1,
        "dense_units": 0,
        "dropout": 0.1,
        "learning_rate": 0.001,
        "batch_size": 64,
        "max_epochs": 200,
        "patience": 10,
        "loss": "mae",
        "seq_cols": ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"],
        "day_cols": ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday"],
    },
}
# Chạy lại test chính thức (docs mục 4.5, bản 27): {tên model: [lý do của lần chạy lại thứ 1, ...]}.
# Mỗi lý do cho phép thêm đúng một lần chạy test. Sửa docs và commit trước khi thêm lý do.
TEST_RERUN_REASONS: dict[str, list[str]] = {}
# Metric đầy đủ của `evaluate` trên test, ghi khi chạy test chính thức (trong RESULTS_DIR)
TEST_METRICS_FILE = "{model}_test_metrics.csv"

# ------------------------------------------------- Hằng số của notebook 00
AUDIT_SPIKE_REVIEW_PCT = 10.0              # ngưỡng để xem lại, không phải để kết luận lỗi

# Tiêu chí chọn mốc Sandy đã dùng (mục 4.1 bước 5), không đổi sau khi đã xem kết quả
SANDY_AUDIT = {
    "target_year": 2012,
    "ref_years": [2007, 2008, 2009, 2010, 2013, 2014, 2015],
    "sensitivity_years": [2002, 2003, 2004, 2005, 2006],
    "window_start": pd.Timestamp("2012-10-25"),
    "window_end": pd.Timestamp("2012-11-10"),
    "window_end_ext": pd.Timestamp("2012-11-17"),   # chỉ dùng khi chạm biên phía sau
    "base_start": pd.Timestamp("2012-10-18"),
    "base_end": pd.Timestamp("2012-10-24"),
    "pre_week_start": pd.Timestamp("2012-10-22"),   # tuần 22–28/10, chỉ để đối chiếu
    "n_sd": 1.0,
    "n_normal_stop": 2,
    "low_load_mw": 19_000,                          # chỉ làm bằng chứng
}
