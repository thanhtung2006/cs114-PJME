"""Cấu hình riêng của model B (XGBoost-raw), chốt trước khi chạy cấu hình đầu tiên.

Đặc tả và lý do: mục 4.5 và 5B của docs/ke-hoach-thuc-nghiem.md.
Cấu hình chung (mốc ngày, seed, cột lịch...) vẫn lấy từ config/settings.py. File này không
ảnh hưởng đến A (config/xgb_settings.py) và C.
"""

from config import settings
from config import xgb_settings as _a      # tham số và các bộ tune của A, tham chiếu chứ không chép

MODEL = "xgb-raw"

# ------------------------------------------------------------- Cột lịch của C
# Theo Hồng Bảo báo ngày 05/12/2026. Chờ đối chiếu với FINAL_MODELS["lstm"] khi gộp nhánh lstm.
C_SEQ_COLS = ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday")
C_DAY_COLS = ("dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday")

# Cột lịch của C -> cột dạng thô của B (bảng ở mục 5B). Cột ngày đặc biệt giữ nguyên tên.
C_TO_RAW = {
    "hour_sin": "hour",
    "hour_cos": "hour",
    "dow_sin": "dayofweek",
    "dow_cos": "dayofweek",
    "doy_sin": "dayofyear",
    "doy_cos": "dayofyear",
    "is_weekend": "is_weekend",
    "is_holiday": "is_holiday",
} | {col: col for col in settings.CAL_FLAG_COLS}
TARGET_HOUR_COL = "hour"                   # B luôn có giờ đích, kể cả khi C không dùng hour_sin/cos


def raw_calendar_cols(c_cols) -> list[str]:
    """Cột lịch dạng thô của B, ứng với các cột lịch của C, cộng thêm giờ đích.

    Thứ tự theo `CAL_RAW_COLS` rồi `CAL_FLAG_COLS`, không phụ thuộc thứ tự cột của C.
    """
    unknown = sorted(set(c_cols) - set(C_TO_RAW))
    if unknown:
        raise ValueError(f"Cột lịch của C không có trong bảng đổi sang dạng thô: {unknown}.")
    chosen = {C_TO_RAW[col] for col in c_cols} | {TARGET_HOUR_COL}
    return [col for col in settings.CAL_RAW_COLS + settings.CAL_FLAG_COLS if col in chosen]


# ------------------------------------------------------------------- Feature
# Bộ cột có tên; cột `features` trong config ghi tên này. Đổi danh sách thì phải đổi tên.
FEATURE_SET = "xgb-raw-v1"
N_PAST_DAYS = settings.LOOKBACK // settings.HORIZON     # 7

# load_d{k}_h{gg}: tải lúc gg giờ ngày D−k, tức X_raw[24·(7−k) + g]. Thứ tự giống cột của X_raw.
LOAD_COLS = [
    f"load_d{k}_h{g:02d}" for k in range(N_PAST_DAYS, 0, -1) for g in range(settings.HORIZON)
]
CAL_COLS = raw_calendar_cols(C_SEQ_COLS + C_DAY_COLS)
HOLIDAY_SOURCE_COL = "is_holiday"          # cột của calendar_features dùng cho cờ lễ D−k
PAST_HOLIDAY_COLS = [f"is_holiday_d{k}" for k in range(1, N_PAST_DAYS + 1)]

FEATURES = LOAD_COLS + CAL_COLS + PAST_HOLIDAY_COLS    # 180 cột, thứ tự cố định

# Nhóm cho permutation importance (mục 5B)
FEATURE_GROUPS = {
    "load_d1": LOAD_COLS[-settings.HORIZON:],
    "load_d2_d7": LOAD_COLS[: -settings.HORIZON],
    "calendar": CAL_COLS,
    "past_holidays": PAST_HOLIDAY_COLS,
}

# --------------------------------------------- Cấu hình chạy (mục 4.5 và 5B)
TARGET = _a.TARGET_Y                       # B không biến đổi target
BASE_PARAMS = _a.BASE_PARAMS               # tham số cố định của A, loss mặc định reg:squarederror
LOSS_SQUARED = _a.LOSS_SQUARED
LOSS_ABSOLUTE = _a.LOSS_ABSOLUTE
LOSSES = _a.LOSSES                         # thứ tự chạy mỗi bộ: squarederror rồi absoluteerror
TUNE_SPACE = _a.TUNE_SPACE
TUNE_PARAM_SETS = _a.TUNE_PARAM_SETS       # 6 bộ của A, đúng thứ tự
TUNE_SPARE_SET = _a.TUNE_SPARE_SET         # bộ dự phòng của A

# Cột config của mỗi lần chạy (dạng gọn): tên bộ cột thay cho danh sách 180 cột
BASE_TRIAL = {"features": FEATURE_SET, "cal_cols": CAL_COLS, "target": TARGET, **BASE_PARAMS}


def _planned_configs() -> tuple[dict, ...]:
    """16 cấu hình theo bảng ở mục 5B.

    "param_set" là tên bộ tham số, "change" ghi vào cột change, "params" là các key thay đổi
    so với BASE_TRIAL.
    """
    base = "mốc"
    plan = [
        {"stage": "baseline", "param_set": base, "change": base, "params": {"loss": LOSS_SQUARED}},
        {"stage": "loss", "param_set": base, "change": LOSS_ABSOLUTE, "params": {"loss": LOSS_ABSOLUTE}},
    ]
    sets = [(f"bộ {k}", values) for k, values in enumerate(TUNE_PARAM_SETS, start=1)]
    for name, values in sets + [("bộ dự phòng", TUNE_SPARE_SET)]:
        params = dict(zip(TUNE_SPACE, values, strict=True))
        plan += [
            {
                "stage": "tune",
                "param_set": name,
                "change": f"{name}, {loss}",
                "params": {**params, "loss": loss},
            }
            for loss in LOSSES
        ]
    return tuple(plan)


PLANNED_CONFIGS = _planned_configs()       # phần tử thứ i là cấu hình #(i + 1)
MAX_CONFIGS = 16                           # khai báo ở mục 5B; Runner chặn cấu hình thứ 17
RUN_VERSION = 1                            # tăng khi phải chạy lại do lỗi code (cơ chế của A)
RERUN_REASONS = {}                         # {phiên bản: lý do}, bắt buộc từ phiên bản 2

# Luật chọn cấu hình cuối và kiểm tra khi train lại: giống A
MAPE_THRESHOLD = _a.MAPE_THRESHOLD
MAPE_TOL = _a.MAPE_TOL
MAX_CLOSE_CONFIGS = _a.MAX_CLOSE_CONFIGS
REFIT_MAPE_TOL = _a.REFIT_MAPE_TOL

# ------------------------------------------------------------------- File kết quả
# results/xgb-raw.csv do log_result ghi theo MODEL; dự báo val của cấu hình cuối do
# save_predictions ghi thành predictions/xgb-raw_val_seed<k>.csv.
RUNS_FILE = f"{MODEL}_runs.csv"            # cùng các cột với xgb_runs.csv
IMPORTANCE_FILE = f"{MODEL}_importance.csv"
RUN_COLS = _a.RUN_COLS
IMPORTANCE_COLS = _a.IMPORTANCE_COLS

# -------------------------------------------------------- Feature importance
PERMUTATION_REPEATS = _a.PERMUTATION_REPEATS
# Khối để gộp mean |SHAP|: mỗi ngày D−k một khối 24 cột, cộng nhóm calendar và past_holidays
SHAP_BLOCKS = {
    f"load_d{k}": [col for col in LOAD_COLS if col.startswith(f"load_d{k}_")]
    for k in range(1, N_PAST_DAYS + 1)
} | {"calendar": CAL_COLS, "past_holidays": PAST_HOLIDAY_COLS}
