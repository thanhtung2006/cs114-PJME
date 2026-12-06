"""Cấu hình riêng của model A (XGBoost), chốt trước khi chạy cấu hình đầu tiên.

Đặc tả và lý do: mục 4.5 và 5A của docs/ke-hoach-thuc-nghiem.md.
Cấu hình chung (mốc ngày, seed, cột lịch...) vẫn lấy từ config/settings.py.
"""

import pandas as pd

from config import settings

MODEL = "xgb"
MAX_CONFIGS = 20                           # ngân sách, tính cả cấu hình mốc

# Nếu phải chạy lại do lỗi code: tăng RUN_VERSION và ghi lý do, ví dụ {2: "..."}, rồi commit.
# Chỉ kết quả của phiên bản hiện tại được dùng, các dòng cũ vẫn được giữ.
RUN_VERSION = 1
RERUN_REASONS = {}

# ----------------------------------------------------------------- Feature
# Đúng 3 ứng viên cho #6–7, chốt trước khi chạy #1. Mỗi dòng là một thay đổi, không tách,
# không gộp và không thêm ứng viên khác.
OBSERVED_CANDIDATES = (
    ("load_d1_h_minus1", "load_d1_h_plus1"),
    ("peak_hour_d1",),
    ("range_d1",),
)

# Thứ tự ở đây cũng là thứ tự cột của model. Tên nhóm dùng cho permutation importance.
FEATURE_GROUPS = {
    "lag": ["lag_24", "lag_48", "lag_168", "same_hour_mean_7d", *OBSERVED_CANDIDATES[0]],
    "d1_stats": [
        "mean_d1", "max_d1", "min_d1", "last_23h",
        *OBSERVED_CANDIDATES[1], *OBSERVED_CANDIDATES[2],
    ],
    "calendar": list(settings.XGB_CAL_COLS),
    "flags": list(settings.CAL_FLAG_COLS),
    "trend": ["trend_d1_vs_prev6", "diff_24_168"],
}
# Bộ 5A (14 cột) không gồm các feature ứng viên
BASE_FEATURES = [
    name
    for group in ("lag", "d1_stats", "calendar")
    for name in FEATURE_GROUPS[group]
    if not any(name in candidate for candidate in OBSERVED_CANDIDATES)
]

# ------------------------------------------------------------ Target, loss
TARGET_Y = "y"
TARGET_RATIO = "y_over_m1"                 # y / M(1), M(1) là mean của ngày D−1
TARGETS = (TARGET_Y, TARGET_RATIO)

LOSS_SQUARED = "reg:squarederror"
LOSS_ABSOLUTE = "reg:absoluteerror"
EVAL_METRICS = {LOSS_SQUARED: "rmse", LOSS_ABSOLUTE: "mae"}   # dùng cho early stopping
LOSSES = tuple(EVAL_METRICS)               # thứ tự chạy khi tune

# ------------------------------------------------------- Tham số cố định
BASE_PARAMS = {
    "loss": LOSS_SQUARED,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 1,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "gamma": 0.0,
    "reg_alpha": 0.0,
    "tree_method": "hist",
    "max_bin": 256,
    "device": "cpu",
    "nthread": 8,
    "max_trees": 10_000,                   # trần an toàn, không tăng khi chạm trần
    "early_stopping_rounds": 200,
}

# ------------------------------------------------- Luật và các bước ablation
MAPE_THRESHOLD = 0.05                      # điểm phần trăm
MAPE_TOL = 1e-9                            # chỉ dùng khi so với MAPE_THRESHOLD

RULE_IMPROVE = "improve"                   # giữ nếu MAPE giảm ít nhất ngưỡng
RULE_NOT_WORSE = "not_worse"               # giữ nếu MAPE không tăng quá ngưỡng
RULE_FLAGS = "flags"                       # luật riêng của nhóm cờ, không dùng ngưỡng

ABLATION_STEPS = (
    {"target": TARGET_RATIO, "rule": RULE_IMPROVE},
    {"add": FEATURE_GROUPS["flags"], "rule": RULE_FLAGS},
    {"add": FEATURE_GROUPS["trend"], "rule": RULE_IMPROVE},
    {"remove": ["lag_168"], "rule": RULE_NOT_WORSE},
)

# Thay đổi feature do quan sát trên val sau ablation, do Thanh Tùng chọn tối đa 2 trong
# OBSERVED_CANDIDATES. None = chưa quyết định, () = quyết định không dùng. Phải commit trước
# khi chạy và không đổi sau khi đã ghi vào xgb_runs.csv. Mỗi thay đổi có dạng:
#   {"add": ["range_d1"], "reason": "..."}
MAX_OBSERVED_CHANGES = 2
OBSERVED_CHANGES = (
    {
        "add": list(OBSERVED_CANDIDATES[0]),
        "reason": (
            "Sai số của #3 tăng theo khoảng cách tới thời điểm dự báo "
            "(0 giờ 1,4% → 16 giờ 5,0%) và cao nhất ở các giờ chiều–tối, mùa hè (JJA 4,30%) và ngày "
            "cao điểm (4,81%). Thêm tải giờ h−1 và h+1 của ngày D−1 để model thấy hình dạng tải quanh "
            "giờ đích của hôm qua, thay vì chỉ một điểm lag_24. Không chọn range_d1 vì là hiệu của "
            "max_d1 và min_d1 đã có. Không chọn peak_hour_d1 vì bảng sai số không cho thấy vấn đề về "
            "thời điểm đỉnh, và giờ đỉnh phần lớn suy ra được từ mùa."
        ),
    },
)

# -------------------------------------------------------------------- Tune
TUNE_SPACE = {
    "learning_rate": (0.02, 0.05),
    "max_depth": (4, 6, 8, 10),
    "min_child_weight": (1, 5, 20, 50),
    "subsample": (0.7, 0.85, 1.0),
    "colsample_bytree": (0.6, 0.8, 1.0),
    "reg_lambda": (1.0, 5.0, 20.0),
}
# Chọn ngẫu nhiên với seed 42 (cách chọn ở mục 5A, có test). Giá trị theo thứ tự của TUNE_SPACE.
TUNE_PARAM_SETS = (
    (0.05, 6, 1, 1.0, 0.8, 5.0),
    (0.05, 8, 1, 0.85, 1.0, 20.0),
    (0.02, 10, 5, 1.0, 0.8, 5.0),
    (0.05, 8, 50, 0.85, 0.8, 1.0),
    (0.02, 10, 5, 1.0, 1.0, 20.0),
    (0.02, 4, 20, 1.0, 0.8, 5.0),
)
TUNE_SPARE_SET = (0.05, 10, 50, 0.7, 1.0, 1.0)   # chỉ dùng khi OBSERVED_CHANGES còn dư
MAX_CLOSE_CONFIGS = 3                      # số cấu hình "sát nhau" tối đa, kể cả cấu hình tốt nhất

# -------------------------------------------------------------- File phụ
RUNS_FILE = "xgb_runs.csv"
VAL_ERRORS_FILE = "xgb_val_errors.csv"
IMPORTANCE_FILE = "xgb_importance.csv"
CURVE_FILE = "xgb_learning_curve.csv"
CURVE_COLS = ["seed", "iteration", "train_mae", "val_mae"]   # iteration tính từ 0, mae đo trên MW
RUN_COLS = [
    "run_time", "git_commit", "run_version", "kind", "config_no", "stage", "change",
    "compared_with", "config", "seed", "val_mape", "val_special_mape",
    "best_iteration", "hit_cap", "decision", "reason",
]
VAL_ERROR_GROUPS = ("overall", "hour", "season", "special_days", "peak_days")
REFIT_MAPE_TOL = 1e-6                      # train lại phải khớp MAPE đã ghi (điểm phần trăm)
REFIT_PRED_TOL_MW = 0.01                   # lệnh test: dự báo val khi train lại khớp file đã lưu (MW)

# ------------------------------------------------------ Feature importance
PERMUTATION_REPEATS = 5
IMPORTANCE_COLS = [
    "git_commit", "run_version", "config_no", "seed", "method", "unit",
    "level", "level_value", "name", "repeat", "value",
]

# ------------------------------------ Hình trong notebooks/xgboost_results.ipynb
# Quy tắc ở mục 5A của docs, được chốt trước khi vẽ và không đổi sau khi xem hình.
# Hai tuần thứ Hai–Chủ nhật của val, chứa ngày 15/1 và 15/7 (chọn theo lịch)
PLOT_WEEK_STARTS = {"DJF": pd.Timestamp("2016-01-11"), "JJA": pd.Timestamp("2016-07-11")}
RESIDUAL_BIN_MW = 500
RESIDUAL_BIN_PCT = 1                       # điểm phần trăm
RESIDUAL_QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
# Sai số và mức thay đổi tải: "âm rõ" nếu cả Pearson và Spearman không lớn hơn ngưỡng này
PERSISTENCE_CLEAR_R = -0.5
PERSISTENCE_EXAMPLE_DAYS = pd.DatetimeIndex(   # các ngày ví dụ trong hai tuần vẽ
    ["2016-01-13", "2016-01-14", "2016-07-13", "2016-07-14", "2016-07-15"]
)
SHAP_TOP_N = 10
FIGURE_FILES = {
    "ablation": "xgb_ablation.png",
    "configs": "xgb_configs.png",
    "loss_pairs": "xgb_loss_pairs.png",
    "learning_curve": "xgb_learning_curve.png",
    "hour_season": "xgb_hour_season.png",
    "weeks": "xgb_weeks.png",
    "residuals": "xgb_residuals.png",
    "persistence": "xgb_persistence.png",
    "shap": "xgb_shap.png",
    "permutation": "xgb_permutation.png",
}
