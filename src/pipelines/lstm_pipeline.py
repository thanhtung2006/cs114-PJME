"""Pipeline LSTM (model C): dựng dữ liệu, model và huấn luyện (mục 5C, 4.5 của docs).

Quy tắc đã chốt được cài đặt ở đây:
- Scaler: StandardScaler, chỉ cho cột tải, fit trên các giờ train trừ giai đoạn Sandy.
- `y` dùng cùng scaler với cột tải; dự báo phải đổi về MW (`predict_mw`) trước khi đánh giá.
- Cột lịch chỉ được chọn theo tên từ `make_calendar_features`, không biến đổi.
- Cột ngày đặc biệt (`CAL_FLAG_COLS`) chỉ được thêm vào `X_day`, không thêm vào `X_seq`.
- Early stopping theo `val_loss`; giờ `imputed` vẫn dùng khi train.

Hình dạng: X_seq (N, 168, 1 + len(seq_cols)), X_day (N, len(day_cols)), y (N, 24).
"""

import copy
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import settings as cfg
from src.calendar_features import make_calendar_features
from src.make_samples import Windows

# Cột lịch của cấu hình mốc, theo thiết kế ban đầu (mục 5C). Có thể đổi khi tune.
SEQ_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"]
DAY_COLS = ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday"]

# Cấu hình mốc. Mọi tham số đã tune đều nằm trong dict này, kể cả loss và bộ cột lịch,
# và không gồm seed. `dense_units = 0` là bỏ lớp Dense ẩn, `dropout` đặt ngay sau LSTM.
BASE_CONFIG = {
    "units": 64,
    "n_layers": 1,
    "dense_units": 64,
    "dropout": 0.1,
    "learning_rate": 1e-3,
    "batch_size": 64,
    "max_epochs": 200,
    "patience": 10,
    "loss": "mae",
    "seq_cols": SEQ_COLS,
    "day_cols": DAY_COLS,
}


def base_config() -> dict:
    """Bản sao của cấu hình mốc, để sửa mà không đổi `BASE_CONFIG`."""
    return copy.deepcopy(BASE_CONFIG)


class LstmData(NamedTuple):
    """Input và đích của một tập; `y` đã scale, `target_index` dùng để tạo bảng dự báo."""

    X_seq: np.ndarray         # (N, LOOKBACK, 1 + len(seq_cols)), kênh 0 là tải đã scale
    X_day: np.ndarray         # (N, len(day_cols))
    y: np.ndarray             # (N, HORIZON), đã scale
    target_index: np.ndarray  # (N, HORIZON), nhãn thời gian


# ------------------------------------------------------------------ Cột lịch
def check_calendar_cols(seq_cols: list[str], day_cols: list[str]) -> None:
    """Báo lỗi nếu chọn cột ngoài danh sách cho phép (mục 4.3 và 5C)."""
    if len(set(seq_cols)) != len(seq_cols) or len(set(day_cols)) != len(day_cols):
        raise ValueError("Danh sách cột lịch có cột bị lặp.")
    bad_seq = set(seq_cols) - set(cfg.LSTM_CAL_COLS)
    if bad_seq:
        raise ValueError(f"X_seq chỉ được dùng cột trong LSTM_CAL_COLS, nhưng có: {sorted(bad_seq)}")
    bad_day = set(day_cols) - set(cfg.LSTM_CAL_COLS) - set(cfg.CAL_FLAG_COLS)
    if bad_day:
        raise ValueError(
            f"X_day chỉ được dùng cột trong LSTM_CAL_COLS và CAL_FLAG_COLS, nhưng có: {sorted(bad_day)}"
        )


# -------------------------------------------------------------------- Scaler
def fit_load_scaler(clean: pd.DataFrame) -> StandardScaler:
    """Fit StandardScaler cho cột tải trên mọi giờ train (nhãn <= 31/12/2015 23:00), trừ Sandy."""
    in_train = clean.index <= cfg.TRAIN_END + pd.Timedelta(hours=23)
    in_sandy = (clean.index >= cfg.SANDY_START) & (clean.index <= cfg.SANDY_END)
    fit_hours = in_train & ~in_sandy
    return StandardScaler().fit(clean.loc[fit_hours, [cfg.LOAD_COL]].to_numpy())


def scale_load(scaler: StandardScaler, mw: np.ndarray) -> np.ndarray:
    """MW -> giá trị đã scale, giữ nguyên shape."""
    mw = np.asarray(mw, dtype="float64")
    return scaler.transform(mw.reshape(-1, 1)).reshape(mw.shape)


def unscale_load(scaler: StandardScaler, scaled: np.ndarray) -> np.ndarray:
    """Giá trị đã scale -> MW, giữ nguyên shape."""
    scaled = np.asarray(scaled, dtype="float64")
    return scaler.inverse_transform(scaled.reshape(-1, 1)).reshape(scaled.shape)


# ------------------------------------------------------------------ Dữ liệu
def calendar_table(clean: pd.DataFrame) -> pd.DataFrame:
    """Tính một lần feature lịch cho toàn bộ chuỗi sạch."""
    return make_calendar_features(clean.index)


def build_data(
    windows: Windows,
    scaler: StandardScaler,
    features: pd.DataFrame,
    seq_cols: list[str],
    day_cols: list[str],
) -> LstmData:
    """Dựng X_seq, X_day và y đã scale cho một tập. Cột lịch chỉ được chọn theo tên."""
    check_calendar_cols(seq_cols, day_cols)
    n_days, lookback = windows.input_index.shape

    # Lịch của từng giờ trong cửa sổ 168 giờ
    seq_pos = features.index.get_indexer(windows.input_index.ravel())
    if (seq_pos < 0).any():
        raise ValueError("Có nhãn thời gian của cửa sổ input không nằm trong bảng lịch.")
    calendar_seq = features[seq_cols].to_numpy("float32")[seq_pos].reshape(n_days, lookback, -1)
    load = scale_load(scaler, windows.X_raw).astype("float32")[..., None]
    X_seq = np.concatenate([load, calendar_seq], axis=-1)

    # Lịch của ngày D: lấy tại giờ 00:00 của ngày D (mọi giờ trong ngày cho cùng giá trị)
    day_pos = features.index.get_indexer(windows.target_index[:, 0])
    if (day_pos < 0).any():
        raise ValueError("Có nhãn thời gian của ngày D không nằm trong bảng lịch.")
    X_day = features[day_cols].to_numpy("float32")[day_pos]

    y = scale_load(scaler, windows.y).astype("float32")
    return LstmData(X_seq=X_seq, X_day=X_day, y=y, target_index=windows.target_index)


def check_data(data: LstmData, name: str) -> None:
    """Kiểm tra nhanh hình dạng và NaN."""
    n_days = len(data.y)
    if data.X_seq.shape[:2] != (n_days, cfg.LOOKBACK):
        raise ValueError(f"{name}: sai shape X_seq {data.X_seq.shape}")
    if data.X_day.shape[0] != n_days:
        raise ValueError(f"{name}: sai shape X_day {data.X_day.shape}")
    if data.y.shape != (n_days, cfg.HORIZON):
        raise ValueError(f"{name}: sai shape y {data.y.shape}")
    for label, array in (("X_seq", data.X_seq), ("X_day", data.X_day), ("y", data.y)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name}: {label} có NaN hoặc vô cực")


# -------------------------------------------------------------------- Model
def build_model(config: dict, n_seq_features: int, n_day_features: int):
    """LSTM đọc X_seq, (dropout), nối với X_day, (Dense ẩn), rồi Dense(24). Cần Keras 3."""
    import keras
    from keras import layers

    seq_in = keras.Input((cfg.LOOKBACK, n_seq_features), name="x_seq")
    day_in = keras.Input((n_day_features,), name="x_day")
    x = seq_in
    for layer in range(config["n_layers"]):
        last = layer == config["n_layers"] - 1
        x = layers.LSTM(config["units"], return_sequences=not last)(x)
    if config["dropout"] > 0:
        x = layers.Dropout(config["dropout"])(x)
    x = layers.Concatenate()([x, day_in])
    if config["dense_units"] > 0:
        x = layers.Dense(config["dense_units"], activation="relu")(x)
    out = layers.Dense(cfg.HORIZON)(x)   # 24 giá trị đã scale, không có activation

    model = keras.Model([seq_in, day_in], out)
    model.compile(optimizer=keras.optimizers.Adam(config["learning_rate"]), loss=config["loss"])
    return model


def train_lstm(train: LstmData, val: LstmData, config: dict, seed: int, verbose: int = 2):
    """Train trên train, early stopping theo `val_loss`. Trả về (model, history, giây)."""
    import keras

    if config["loss"] not in ("mse", "mae"):
        raise ValueError(f"loss = {config['loss']!r}, KH chỉ cho chọn 'mse' hoặc 'mae'.")
    keras.utils.set_random_seed(seed)   # đặt seed của Python, NumPy và backend
    model = build_model(config, train.X_seq.shape[-1], train.X_day.shape[-1])
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=config["patience"], restore_best_weights=True
    )

    start = time.perf_counter()
    history = model.fit(
        {"x_seq": train.X_seq, "x_day": train.X_day},
        train.y,
        validation_data=({"x_seq": val.X_seq, "x_day": val.X_day}, val.y),
        epochs=config["max_epochs"],
        batch_size=config["batch_size"],
        shuffle=True,
        callbacks=[stop],
        verbose=verbose,
    )
    return model, history, time.perf_counter() - start


def predict_mw(model, data: LstmData, scaler: StandardScaler) -> np.ndarray:
    """Dự báo (N, 24) đã đổi về MW, sẵn sàng cho `to_predictions`."""
    scaled = model.predict({"x_seq": data.X_seq, "x_day": data.X_day}, verbose=0)
    return unscale_load(scaler, scaled)


def hardware_name() -> str:
    """Mô tả phần cứng để ghi vào kết quả."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    return f"GPU x{len(gpus)}" if gpus else "CPU"
