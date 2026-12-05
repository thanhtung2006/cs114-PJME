"""Dữ liệu giả và hàm train giả cho các test của model A và B. Không train trên dữ liệu thật."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from conftest import make_cfg

from config import xgb_raw_settings, xgb_settings

# Val có 17/02/2020 (Ngày Washington) và 18/02/2020 (ngày sau lễ), nên có nhóm special_days
TOY_SPLITS = {
    "train": (pd.Timestamp("2020-01-08"), pd.Timestamp("2020-02-09")),
    "val": (pd.Timestamp("2020-02-10"), pd.Timestamp("2020-03-01")),
    "test": (pd.Timestamp("2020-03-02"), pd.Timestamp("2020-03-10")),
}
N_VAL_DAYS = 21


def make_xcfg(**overrides) -> SimpleNamespace:
    """Bản sao của xgb_settings, có thể thay một số key mà không ảnh hưởng config thật."""
    values = {name: getattr(xgb_settings, name) for name in dir(xgb_settings) if name.isupper()}
    unknown = set(overrides) - set(values)
    assert not unknown, f"Key không có trong xgb_settings: {unknown}"
    return SimpleNamespace(**(values | overrides))


def make_rcfg(**overrides) -> SimpleNamespace:
    """Bản sao của xgb_raw_settings (model B), có thể thay một số key như make_xcfg."""
    values = {name: getattr(xgb_raw_settings, name) for name in dir(xgb_raw_settings) if name.isupper()}
    unknown = set(overrides) - set(values)
    assert not unknown, f"Key không có trong xgb_raw_settings: {unknown}"
    return SimpleNamespace(**(values | overrides))


def make_toy_load() -> pd.DataFrame:
    """Bảng sạch giả gồm 70 ngày, tải đổi theo giờ, theo ngày và có nhiễu."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2020-01-01", periods=24 * 70, freq="h", name="datetime")
    daily = np.repeat(rng.normal(0, 2_000, 70), 24)
    shape = 5_000 * np.sin(2 * np.pi * (index.hour - 8) / 24)
    load = 30_000 + daily + shape + rng.normal(0, 300, len(index))
    return pd.DataFrame({"PJME_MW": load, "imputed": 0}, index=index)


def make_toy_cfg(tmp_path) -> SimpleNamespace:
    """Config dùng split giả và chỉ ghi vào thư mục tạm."""
    return make_cfg(
        SPLITS=TOY_SPLITS,
        RESULTS_DIR=tmp_path / "results",
        PREDICTIONS_DIR=tmp_path / "predictions",
    )


class FakeFit:
    """Hàm train giả: dự báo val lệch đúng `error(trial, seed)` phần trăm ở mọi giờ.

    Vì sai số bằng nhau ở mọi giờ nên overall MAPE và special_days MAPE đều bằng số này.
    Nếu có `history` thì ghi loss giả của 15 vòng.
    """

    def __init__(self, error, best_iteration=10):
        self.error = error
        self.best_iteration = best_iteration
        self.calls = []

    def __call__(self, trial, train, val, seed, history=None):
        assert len(val.y) == N_VAL_DAYS and train.target_index.max() < val.target_index.min()
        self.calls.append((trial, seed))
        if history is not None:
            losses = [float(seed + i) for i in range(15)]
            history |= {"train": {"mae": losses}, "val": {"mae": [2 * x for x in losses]}}
        return SimpleNamespace(
            y_pred=val.y * (1 + self.error(trial, seed) / 100),
            best_iteration=self.best_iteration,
            hit_cap=False,
            train_seconds=0.1,
        )
