"""Test train và importance của model B bằng xgboost thật, chỉ dùng dữ liệu giả và ít cây.

Cần requirements-xgb.txt; máy không cài xgboost thì cả file được bỏ qua.
"""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from xgb_testing import make_rcfg, make_toy_cfg, make_toy_load

pytest.importorskip("xgboost")

from config import xgb_raw_settings as rcfg  # noqa: E402
from entrypoint import run_xgboost_raw as script  # noqa: E402
from src import evaluate as evaluate_module  # noqa: E402
from src.make_samples import get_target_days, make_windows  # noqa: E402
from src.pipelines import xgboost_experiment as ex  # noqa: E402
from src.pipelines import xgboost_importance as xi  # noqa: E402
from src.pipelines import xgboost_model as xm  # noqa: E402
from src.pipelines import xgboost_raw_experiment as rex  # noqa: E402
from src.pipelines import xgboost_raw_importance as rxi  # noqa: E402
from src.pipelines.xgboost_raw_features import build_raw_features, make_raw_features  # noqa: E402

SMALL = {"max_trees": 15, "early_stopping_rounds": 5, "nthread": 2}
GROUPS = ["load_d1", "load_d2_d7", "calendar", "past_holidays"]
BLOCKS = [f"load_d{k}" for k in range(1, 8)] + ["calendar", "past_holidays"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """(train, val) của dữ liệu giả."""
    clean = make_toy_load()
    days = get_target_days(clean, make_toy_cfg(tmp_path_factory.mktemp("toy"))).days
    return make_windows(clean, days["train"]), make_windows(clean, days["val"])


@pytest.fixture(scope="module")
def raw_fit(data):
    """Một lần train của B với tham số nhỏ, có lấy mẫu cột."""
    trial = {**rex.planned_trials()[2][1], "learning_rate": 0.3, "max_depth": 3, **SMALL}
    return xm.fit_model(trial, *data, 42, make_features=make_raw_features)


def make_score(y):
    """MAPE giả lập để test permutation (chạy thật thì dùng evaluate)."""
    return lambda y_pred: float((np.abs(y - y_pred) / y).mean() * 100)


def test_fit_uses_the_180_raw_columns(data, raw_fit):
    val = data[1]
    pd.testing.assert_frame_equal(raw_fit.X_val, build_raw_features(val.X_raw, val.target_index))
    assert raw_fit.booster.feature_names == rcfg.FEATURES
    assert raw_fit.y_pred.shape == val.y.shape and np.isfinite(raw_fit.y_pred).all()


def test_shap_by_block_sums_columns(data, raw_fit):
    shap = xi.shap_importance(raw_fit, data[1].target_index, "y")
    blocks = rxi.shap_by_block(shap)
    assert list(blocks.columns) == xi.VALUE_COLS and set(blocks["method"]) == {"shap_block"}
    assert set(blocks["unit"]) == {"MW"}
    for (level, value), group in blocks.groupby(["level", "level_value"], sort=False):
        assert list(group["name"]) == BLOCKS
        part = shap[(shap["level"] == level) & (shap["level_value"] == value)].set_index("name")
        for block, names in rcfg.SHAP_BLOCKS.items():
            actual = group.set_index("name").loc[block, "value"]
            assert actual == pytest.approx(part.loc[names, "value"].sum())
    n_levels = shap[["level", "level_value"]].drop_duplicates().shape[0]
    assert len(blocks) == n_levels * len(BLOCKS)


def test_shap_blocks_cover_every_column_once():
    names = [name for block in rcfg.SHAP_BLOCKS.values() for name in block]
    assert sorted(names) == sorted(rcfg.FEATURES) and len(names) == 180
    assert [len(names) for names in rcfg.SHAP_BLOCKS.values()] == [24] * 7 + [5, 7]
    assert rcfg.SHAP_BLOCKS["load_d1"] == rcfg.FEATURE_GROUPS["load_d1"]


def test_shap_by_block_rejects_unknown_column(data, raw_fit):
    shap = xi.shap_importance(raw_fit, data[1].target_index, "y")
    shap.loc[0, "name"] = "lag_24"
    with pytest.raises(ValueError, match="SHAP_BLOCKS"):
        rxi.shap_by_block(shap)


def test_compute_raw_importance(data, raw_fit):
    val = data[1]
    table = rxi.compute_raw_importance(raw_fit, val, "y", make_score(val.y))
    assert list(table.columns) == xi.VALUE_COLS
    assert set(table["method"]) == {"shap", "shap_block", "permutation"}    # không có gain
    perm = table[table["method"] == "permutation"]
    assert list(dict.fromkeys(perm["name"])) == GROUPS
    assert (perm.groupby("name")["repeat"].nunique() == rcfg.PERMUTATION_REPEATS).all()
    assert len(perm) == 4 * rcfg.PERMUTATION_REPEATS
    shap = table[(table["method"] == "shap") & (table["level"] == "overall")]
    assert list(shap["name"]) == rcfg.FEATURES


def test_make_runner_uses_raw_features(monkeypatch):
    """Runner của script dùng hàm train của A với hàm tạo feature của B và config của B."""
    captured = {}

    def fake_runner(clean, fit, **kwargs):
        captured.update(clean=clean, fit=fit, **kwargs)
        return "runner"

    monkeypatch.setattr(script, "load_clean", lambda: "clean")
    monkeypatch.setattr(script.experiment, "Runner", fake_runner)
    assert script.make_runner() == "runner"
    fit = captured["fit"]
    assert isinstance(fit, partial) and fit.func is xm.fit_model
    assert fit.keywords == {"make_features": make_raw_features}
    assert captured["clean"] == "clean" and captured["xcfg"] is rcfg


def test_full_pipeline_on_toy_data(tmp_path, monkeypatch, capsys):
    """Chạy baseline, tune, final bằng xgboost thật trên dữ liệu giả, với rất ít cây."""
    for module in (ex, evaluate_module):
        monkeypatch.setattr(module, "get_git_commit", lambda *args, **kwargs: "abc123")
    toy_rcfg = make_rcfg(BASE_TRIAL={**rcfg.BASE_TRIAL, **SMALL})
    fit = partial(xm.fit_model, make_features=make_raw_features)
    runner = ex.Runner(make_toy_load(), fit, make_toy_cfg(tmp_path), toy_rcfg)
    rex.run_baseline(runner)
    assert len(rex.run_tune(runner)) == 16 and len(runner.tried_configs()) == 16

    script.print_final(runner)
    assert "Cấu hình cuối" in capsys.readouterr().out
    (final,) = runner.rows("final")
    seeds = [int(seed) for seed in final["change"].removeprefix("seeds: ").split(", ")]
    chosen = rex.planned_trials(toy_rcfg)[int(final["config_no"]) - 1][1]
    assert seeds == ([42, 43, 44] if ex.is_sampled(chosen) else [42])

    saved = pd.read_csv(tmp_path / "results" / "xgb-raw_importance.csv")
    assert list(saved.columns) == rcfg.IMPORTANCE_COLS
    assert sorted(saved["seed"].unique()) == seeds
    assert set(saved["method"]) == {"shap", "shap_block", "permutation"}
    names = sorted(path.name for path in (tmp_path / "predictions").iterdir())
    assert names == [f"xgb-raw_val_seed{seed}.csv" for seed in seeds]
