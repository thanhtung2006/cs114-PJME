"""Test cho entrypoint/run_baseline.py: ghi đủ hai file nhưng chỉ tính metric trên val.

Với --log (test chính thức, bản 27) thì ghi results/naive.csv; phần đó chỉ test bằng dữ liệu giả.
"""

import numpy as np
import pandas as pd
import pytest
from conftest import make_cfg
from xgb_testing import make_toy_cfg, make_toy_load

from entrypoint import run_baseline as rb
from src import evaluate as evaluate_module
from src.evaluate import LockedTestError, load_all_results, load_predictions


def test_run_baseline_only_scores_val(clean, tmp_path, monkeypatch):
    scored_splits = []
    real_evaluate = rb.evaluate

    def spy(pred, split, *args, **kwargs):
        scored_splits.append(split)
        assert split == "val", "run_baseline không được tính metric trên test"
        return real_evaluate(pred, split, *args, **kwargs)

    monkeypatch.setattr(rb, "evaluate", spy)
    config = make_cfg(PREDICTIONS_DIR=tmp_path / "predictions", RESULTS_DIR=tmp_path / "results")
    paths, metrics = rb.run_baseline(clean, config)

    assert scored_splits == ["val"]
    assert {split: path.name for split, path in paths.items()} == {
        "val": "naive_val.csv",
        "test": "naive_test.csv",
    }
    assert "year" not in set(metrics["group"])
    assert not (tmp_path / "results").exists()         # chưa ghi naive vào file kết quả

    lagged = clean["PJME_MW"].shift(168)
    for split, n_hours in {"val": 24 * 366, "test": 24 * 579}.items():
        pred = load_predictions(paths[split])
        assert len(pred) == n_hours
        np.testing.assert_array_equal(pred["y_pred"], lagged.loc[pred["datetime"]])


# ---------------------------------------------------- Test chính thức (--log)
# Dữ liệu giả: train, val và test giả trong năm 2020, không đọc tập test thật.

FINAL = {"xgb": {"loss": "reg:absoluteerror"}, "lstm": {"loss": "mae"}}


@pytest.fixture
def git_commit(monkeypatch):
    current = {"value": "abc123"}
    monkeypatch.setattr(evaluate_module, "get_git_commit", lambda *args, **kwargs: current["value"])
    return current


@pytest.fixture
def toy(tmp_path, git_commit):
    """Bảng sạch giả và config giả đã chốt A và C, có sẵn file dự báo naive (như run_baseline)."""
    clean, cfg = make_toy_load(), make_toy_cfg(tmp_path)
    cfg.REPORT_YEAR = 2020
    cfg.FINAL_MODELS = FINAL
    rb.run_baseline(clean, cfg)
    return clean, cfg


def snapshot(cfg):
    folders = [cfg.RESULTS_DIR, cfg.PREDICTIONS_DIR]
    return {p: p.read_bytes() for folder in folders if folder.exists() for p in folder.iterdir()}


def test_log_naive_writes_one_row_and_metrics(toy):
    clean, cfg = toy
    row = rb.log_naive(clean, cfg)
    results = load_all_results(cfg.RESULTS_DIR, cfg)
    assert len(results) == 1 and results.loc[0, "model"] == "naive"
    assert results.loc[0, "config"] == "{}" and pd.isna(results.loc[0, "seed"])
    assert results.loc[0, "n_configs"] == 0
    assert row["test_mape"] == pytest.approx(results.loc[0, "test_mape"])
    assert results[["val_mape", "test_mape", "test_mape_2017"]].notna().all(axis=None)

    metrics = pd.read_csv(cfg.RESULTS_DIR / "naive_test_metrics.csv")
    assert metrics["seed"].isna().all() and "year" in set(metrics["group"])
    overall = metrics.loc[metrics["group"] == "overall", "mape"].iloc[0]
    assert overall == pytest.approx(results.loc[0, "test_mape"])
    assert cfg.FINAL_MODELS == FINAL


def test_log_naive_runs_only_once(toy):
    clean, cfg = toy
    rb.log_naive(clean, cfg)
    before = snapshot(cfg)
    with pytest.raises(LockedTestError, match="chỉ chạy một lần"):
        rb.log_naive(clean, cfg)
    assert snapshot(cfg) == before


def test_log_naive_needs_open_gate_and_committed_code(toy, git_commit):
    clean, cfg = toy
    before = snapshot(cfg)
    cfg.FINAL_MODELS = {"xgb": FINAL["xgb"]}
    with pytest.raises(LockedTestError, match="lstm"):
        rb.log_naive(clean, cfg)
    cfg.FINAL_MODELS = FINAL
    git_commit["value"] = "abc123-dirty"
    with pytest.raises(LockedTestError, match="commit"):
        rb.log_naive(clean, cfg)
    assert snapshot(cfg) == before


def test_main_only_logs_with_flag(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(rb, "load_clean", lambda: "clean")
    monkeypatch.setattr(rb, "get_target_days", lambda clean: type("T", (), {"days": {}, "excluded": pd.DataFrame()})())
    monkeypatch.setattr(rb, "run_baseline", lambda clean: ({}, pd.DataFrame({"mape": [1.0]})))
    monkeypatch.setattr(rb, "require_first_test_run", lambda model, n: calls.append(("gate", model, n)))
    monkeypatch.setattr(rb, "log_naive", lambda clean: calls.append("log") or dict.fromkeys(
        ["val_mape", "test_mape", "test_mae", "test_rmse", "test_mape_2017"], 1.0))

    rb.main([])
    assert calls == [] and "Chưa tính metric trên test" in capsys.readouterr().out
    rb.main(["--log"])
    assert calls == [("gate", "naive", 1), "log"]
