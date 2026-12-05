"""Cấu hình riêng của model B (XGBoost-raw), chốt trước khi chạy cấu hình đầu tiên.

Đặc tả và lý do: mục 4.5 và 5B của docs/ke-hoach-thuc-nghiem.md.
Cấu hình chung (mốc ngày, seed, cột lịch...) vẫn lấy từ config/settings.py. File này không
ảnh hưởng đến A (config/xgb_settings.py) và C.
"""

from config import settings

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
