"""Test lệnh test chính thức của model A (mục 4.5 và 5A, bản 27).

Dùng hàm train giả và hàm dự báo giả trên dữ liệu giả, nên không cần xgboost và không có
cửa sổ test thật nào được tạo.
"""

import json

import numpy as np
import pandas as pd
import pytest
from xgb_testing import TOY_SPLITS, FakeFit, make_toy_cfg, make_toy_load, make_xcfg

from src import evaluate as evaluate_module
from src.evaluate import LockedTestError, load_predictions, save_predictions
from src.make_samples import make_windows, to_predictions
from src.pipelines import xgboost_experiment as ex
from src.pipelines import xgboost_final_test as ft

LOCKED = {**ex.baseline_trial(), "loss": "reg:absoluteerror", "colsample_bytree": 0.8}
LSTM = {"loss": "mae", "units": 64}
TEST_START = np.datetime64(TOY_SPLITS["test"][0])
TEST_ERROR = 0.02                                   # dự báo test giả lệch đúng 2%


def toy_error(trial, seed):
    """Sai số val giả (%), khác nhau theo seed."""
    return 4.0 + (seed - 42) / 10


@pytest.fixture
def git_commit(monkeypatch):
    current = {"value": "abc123"}
    for module in (ex, evaluate_module):
        monkeypatch.setattr(module, "get_git_commit", lambda *args, **kwargs: current["value"])
    return current


@pytest.fixture
def windows_spy(monkeypatch):
    """Ghi lại các ngày D được tạo cửa sổ trong lệnh test."""
    requested = []

    def spy(clean, days):
        requested.append(pd.DatetimeIndex(days))
        return make_windows(clean, days)

    monkeypatch.setattr(ft, "make_windows", spy)
    return requested


def made_test_windows(requested):
    return any((days >= TEST_START).any() for days in requested)


def fake_predict(fit, windows, trial):
    """Dự báo giả: lệch đúng TEST_ERROR so với y thật."""
    assert trial == LOCKED
    return windows.y * (1 + TEST_ERROR)


@pytest.fixture
def make_runner(tmp_path, git_commit):
    """Runner có kết quả của cấu hình đã chốt với các seed, dòng final và dự báo val đã lưu."""
    clean, cfg = make_toy_load(), make_toy_cfg(tmp_path)
    cfg.REPORT_YEAR = 2020                          # năm báo cáo riêng nằm trong tập test giả

    def build(trial=LOCKED, locked=LOCKED, seeds=(42, 43, 44), error=toy_error):
        runner = ex.Runner(clean, FakeFit(error), cfg, make_xcfg(OBSERVED_CHANGES=()))
        for seed in seeds:
            runner.run(trial, stage="seed", change=f"seed {seed}", seed=seed)
            y_pred = runner.val.y * (1 + error(trial, seed) / 100)
            pred = to_predictions(runner.val.target_index, y_pred, clean)
            save_predictions(pred, "xgb", "val", clean, seed=seed, cfg=cfg)
        runner.append("final", [{"config_no": 1, "config": ex.trial_key(trial)}], "abc123")
        runner.cfg.FINAL_MODELS = {"xgb": locked, "lstm": LSTM}
        runner.fit.calls.clear()
        return runner

    return build


def snapshot(runner):
    """Nội dung mọi file trong results/ và predictions/."""
    folders = (runner.cfg.RESULTS_DIR, runner.cfg.PREDICTIONS_DIR)
    return {path: path.read_bytes() for folder in folders for path in folder.iterdir()}


def test_test_run_writes_predictions_rows_and_metrics(make_runner, windows_spy):
    runner = make_runner()
    final_models = json.dumps(runner.cfg.FINAL_MODELS)
    table = ft.run_test(runner, fake_predict)

    assert runner.fit.calls == [(LOCKED, seed) for seed in (42, 43, 44)]   # train lại mọi seed
    assert list(table["seed"]) == [42, 43, 44]
    assert (table["val_gap_mw"] == 0).all() and (table["best_iteration"] == 10).all()
    assert list(table["val_mape"]) == pytest.approx([4.0, 4.1, 4.2])
    assert list(table["test_mape"]) == pytest.approx([2.0] * 3)

    names = sorted(path.name for path in runner.cfg.PREDICTIONS_DIR.glob("xgb_test*.csv"))
    assert names == [f"xgb_test_seed{seed}.csv" for seed in (42, 43, 44)]
    pred = load_predictions(runner.cfg.PREDICTIONS_DIR / names[0])
    assert (pred["datetime"] >= TEST_START).all()
    np.testing.assert_allclose(pred["y_pred"], pred["y_true"] * (1 + TEST_ERROR))

    results = evaluate_module.load_all_results(runner.cfg.RESULTS_DIR, runner.cfg)
    tested = results[results["test_mape"].notna()]
    assert list(tested["seed"]) == [42, 43, 44] and set(tested["model"]) == {"xgb"}
    assert set(tested["config"]) == {ex.trial_key(LOCKED)} and set(tested["n_configs"]) == {1}
    assert list(tested["val_mape"]) == pytest.approx([4.0, 4.1, 4.2])
    assert list(tested["test_mape_2017"].isna()) == [False] * 3             # nhóm năm báo cáo có giá trị

    metrics = pd.read_csv(runner.cfg.RESULTS_DIR / "xgb_test_metrics.csv")
    assert list(metrics.columns) == evaluate_module.TEST_METRICS_COLS
    assert list(metrics["seed"].unique()) == [42, 43, 44]
    # Tập test giả (03/2020) không có ngày đặc biệt nên không có nhóm special_days
    assert {"overall", "year", "hour", "season", "day_type", "peak_days"} <= set(metrics["group"])
    assert json.dumps(runner.cfg.FINAL_MODELS) == final_models            # không sửa FINAL_MODELS
    assert made_test_windows(windows_spy)


def test_second_run_is_blocked(make_runner, windows_spy):
    runner = make_runner()
    ft.run_test(runner, fake_predict)
    before, n_calls = snapshot(runner), len(runner.fit.calls)
    windows_spy.clear()
    with pytest.raises(LockedTestError, match="chỉ chạy một lần"):
        ft.run_test(runner, fake_predict)
    assert snapshot(runner) == before and len(runner.fit.calls) == n_calls
    assert windows_spy == []


def test_rerun_is_allowed_with_a_declared_reason(make_runner):
    runner = make_runner()
    ft.run_test(runner, fake_predict)
    runner.cfg.TEST_RERUN_REASONS = {"xgb": ["Sửa lỗi đọc dữ liệu test"]}
    ft.run_test(runner, fake_predict)
    results = evaluate_module.load_all_results(runner.cfg.RESULTS_DIR, runner.cfg)
    assert results["test_mape"].notna().sum() == 6                        # dòng cũ được giữ


def changed_saved_val(runner, seed, shift):
    path = runner.cfg.PREDICTIONS_DIR / f"xgb_val_seed{seed}.csv"
    pred = load_predictions(path)
    pred["y_pred"] += shift
    save_predictions(pred, "xgb", "val", runner.clean, seed=seed, cfg=runner.cfg)


class LateBestIteration(FakeFit):
    """Seed 44 ra best_iteration khác lúc tune."""

    def __call__(self, trial, train, val, seed, history=None):
        result = super().__call__(trial, train, val, seed, history)
        result.best_iteration += seed == 44
        return result


@pytest.mark.parametrize("case", ["best_iteration", "val_gap", "mape"])
def test_failed_seed_stops_before_test_windows(make_runner, windows_spy, case):
    """Seed cuối không đạt thì dừng: không tạo cửa sổ test, không ghi gì, kể cả cho seed đã đạt."""
    runner = make_runner()
    if case == "best_iteration":
        runner.fit = LateBestIteration(toy_error)
        message = "best_iteration"
    elif case == "val_gap":
        changed_saved_val(runner, 44, 0.02)                # MAPE đã ghi không đổi, chỉ file lệch
        message = "vượt ngưỡng 0.01"
    else:
        runner.fit = FakeFit(lambda trial, seed: toy_error(trial, seed) + (1e-4 if seed == 44 else 0))
        message = "MAPE"
    before = snapshot(runner)
    with pytest.raises(ex.StepError, match=message):
        ft.run_test(runner, fake_predict)
    assert len(runner.fit.calls) == 3
    assert not made_test_windows(windows_spy)
    assert snapshot(runner) == before


def test_gap_within_tolerance_passes(make_runner):
    runner = make_runner()
    changed_saved_val(runner, 43, 0.009)
    table = ft.run_test(runner, fake_predict)
    assert table.set_index("seed").loc[43, "val_gap_mw"] == pytest.approx(0.009, abs=1e-6)


def test_tolerance_is_0_01_mw():
    assert make_xcfg().REFIT_PRED_TOL_MW == 0.01


@pytest.mark.parametrize(
    "final_models",
    [
        {"xgb": {**LOCKED, "max_depth": 4}, "lstm": LSTM},   # khác dòng final
        {"lstm": LSTM},                                       # chưa chốt A
    ],
)
def test_wrong_final_models_is_rejected(make_runner, windows_spy, final_models):
    runner = make_runner()
    runner.cfg.FINAL_MODELS = final_models
    before = snapshot(runner)
    with pytest.raises(ex.StepError, match="FINAL_MODELS"):
        ft.run_test(runner, fake_predict)
    assert runner.fit.calls == [] and windows_spy == [] and snapshot(runner) == before


def test_gate_needs_lstm_in_final_models(make_runner, windows_spy):
    runner = make_runner()
    runner.cfg.FINAL_MODELS = {"xgb": LOCKED}
    with pytest.raises(LockedTestError, match="lstm"):
        ft.run_test(runner, fake_predict)
    assert runner.fit.calls == [] and windows_spy == []


def test_not_sampled_config_uses_only_seed_42(make_runner):
    trial = {**LOCKED, "colsample_bytree": 1.0}
    runner = make_runner(trial=trial, locked=trial, seeds=(42,))
    table = ft.run_test(runner, lambda fit, windows, _: windows.y * (1 + TEST_ERROR))
    assert list(table["seed"]) == [42]
    assert sorted(p.name for p in runner.cfg.PREDICTIONS_DIR.glob("xgb_test*")) == ["xgb_test_seed42.csv"]


def test_missing_seed_is_rejected(make_runner, windows_spy):
    runner = make_runner(seeds=(42, 43))
    with pytest.raises(ex.StepError, match="seed 44"):
        ft.run_test(runner, fake_predict)
    assert not made_test_windows(windows_spy)


def test_code_must_stay_committed(make_runner, git_commit, windows_spy):
    runner = make_runner()
    git_commit["value"] = "abc123-dirty"
    with pytest.raises(LockedTestError, match="commit"):
        ft.run_test(runner, fake_predict)
    assert runner.fit.calls == []

    git_commit["value"] = "abc123"

    def change_code_while_predicting(fit, windows, trial):
        git_commit["value"] = "abc123-dirty"
        return fake_predict(fit, windows, trial)

    before = snapshot(runner)
    with pytest.raises(ex.StepError, match="commit"):
        ft.run_test(runner, change_code_while_predicting)
    assert snapshot(runner) == before
