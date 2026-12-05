"""Test quy trình chạy của model B: 16 cấu hình, chặn cấu hình thứ 17, commit, file kết quả, seed.

Dùng hàm train giả trên dữ liệu giả, nên không cần xgboost và không có kết quả thật nào.
"""

import inspect

import numpy as np
import pandas as pd
import pytest
from xgb_testing import TOY_SPLITS, FakeFit, make_rcfg, make_toy_cfg, make_toy_load

from config import settings
from config import xgb_raw_settings as rcfg
from config import xgb_settings as xcfg
from entrypoint import run_xgboost_raw as script
from src import evaluate as evaluate_module
from src.evaluate import load_predictions
from src.pipelines import xgboost_experiment as ex
from src.pipelines import xgboost_raw_experiment as rex

SQUARED, ABSOLUTE = "reg:squarederror", "reg:absoluteerror"
NOT_SAMPLED_NOS = {1, 2, 11, 12}           # subsample = colsample_bytree = 1


def trial_of(number: int) -> dict:
    return rex.planned_trials()[number - 1][1]


def errors(values: dict[int, float], default: float = 6.0, shifts: dict | None = None):
    """Sai số giả (%) theo số thứ tự cấu hình; `shifts[(số thứ tự, seed)]` cộng thêm."""
    numbers = {ex.trial_key(trial): no for no, (_, trial) in enumerate(rex.planned_trials(), 1)}
    shifts = shifts or {}

    def error(trial, seed):
        number = numbers[ex.trial_key(trial)]
        return values.get(number, default) + shifts.get((number, seed), 0.0)

    return error


@pytest.fixture
def git_commit(monkeypatch):
    """Commit giả, có thể đổi trong test; git_commit["value"] là giá trị hiện tại."""
    current = {"value": "abc123"}
    for module in (ex, evaluate_module):
        monkeypatch.setattr(module, "get_git_commit", lambda *args, **kwargs: current["value"])
    return current


@pytest.fixture
def make_runner(tmp_path, git_commit):
    """Tạo Runner của B dùng chung thư mục tạm, để mô phỏng việc chạy lại script."""
    clean, cfg = make_toy_load(), make_toy_cfg(tmp_path)

    def build(error=None, config=rcfg):
        return ex.Runner(clean, FakeFit(error or errors({})), cfg, config)

    return build


def files(path) -> list[str]:
    return sorted(item.name for item in path.iterdir()) if path.exists() else []


def fake_explain(fit, val, target, score):
    """Bảng importance giả; score của chính dự báo phải là overall MAPE."""
    row = {"method": "fake", "unit": target, "level": "overall", "level_value": "all"}
    return pd.DataFrame([{**row, "name": "x", "repeat": 0, "value": score(fit.y_pred)}])


# ------------------------------------------------------------- 16 cấu hình
def test_config_refers_to_a_instead_of_copying():
    assert rcfg.BASE_PARAMS is xcfg.BASE_PARAMS
    assert rcfg.TUNE_SPACE is xcfg.TUNE_SPACE
    assert rcfg.TUNE_PARAM_SETS is xcfg.TUNE_PARAM_SETS
    assert rcfg.TUNE_SPARE_SET is xcfg.TUNE_SPARE_SET
    assert rcfg.LOSSES == (SQUARED, ABSOLUTE)
    for name in ("RUN_COLS", "IMPORTANCE_COLS", "MAPE_THRESHOLD", "MAPE_TOL", "MAX_CLOSE_CONFIGS",
                 "REFIT_MAPE_TOL", "PERMUTATION_REPEATS"):
        assert getattr(rcfg, name) == getattr(xcfg, name), name


def test_plan_matches_table_5b():
    """Thứ tự và nội dung của 16 cấu hình khớp bảng ở mục 5B và các bộ của A."""
    plan = rex.planned_trials()
    assert len(plan) == rcfg.MAX_CONFIGS == 16

    sets = [dict(zip(xcfg.TUNE_SPACE, values, strict=True)) for values in xcfg.TUNE_PARAM_SETS]
    spare = dict(zip(xcfg.TUNE_SPACE, xcfg.TUNE_SPARE_SET, strict=True))
    expected = [
        ("baseline", "mốc", {}, SQUARED),
        ("loss", ABSOLUTE, {}, ABSOLUTE),
    ]
    for k, params in enumerate(sets, start=1):
        expected += [("tune", f"bộ {k}, {loss}", params, loss) for loss in (SQUARED, ABSOLUTE)]
    expected += [("tune", f"bộ dự phòng, {loss}", spare, loss) for loss in (SQUARED, ABSOLUTE)]

    base = {"features": "xgb-raw-v1", "cal_cols": rcfg.CAL_COLS, "target": "y"}
    for (entry, trial), (stage, change, params, loss) in zip(plan, expected, strict=True):
        assert (entry["stage"], entry["change"]) == (stage, change)
        assert trial == {**base, **xcfg.BASE_PARAMS, **params, "loss": loss}
    assert xcfg.BASE_PARAMS["loss"] == SQUARED


def test_plan_has_no_test_metric_or_feature_list():
    """Cột config dạng gọn: tên bộ cột thay cho 180 cột, không có seed."""
    for _, trial in rex.planned_trials():
        assert trial["features"] == rcfg.FEATURE_SET and "seed" not in trial
        assert trial["cal_cols"] == ["hour", "dayofweek", "dayofyear", "is_weekend", "is_holiday"]


@pytest.mark.parametrize("change", ["extra", "duplicate", "missing"])
def test_plan_must_have_16_different_configs(change):
    plan = list(rcfg.PLANNED_CONFIGS)
    if change == "extra":
        plan.append({**plan[-1], "params": {**plan[-1]["params"], "max_depth": 3}})
    elif change == "duplicate":
        plan[-1] = plan[-2]
    else:
        plan.pop()
    with pytest.raises(ValueError, match="16"):
        rex.planned_trials(make_rcfg(PLANNED_CONFIGS=tuple(plan)))


def test_list_table():
    table = rex.list_configs()
    assert list(table["config_no"]) == list(range(1, 17))
    assert list(table["loss"]) == [SQUARED, ABSOLUTE] * 8
    assert list(table["param_set"]) == ["mốc"] * 2 + [
        name for name in [f"bộ {k}" for k in range(1, 7)] + ["bộ dự phòng"] for _ in range(2)
    ]
    not_sampled = set(table.loc[~table["sampled"], "config_no"])
    assert not_sampled == NOT_SAMPLED_NOS
    assert (table["final_seeds"] == np.where(table["sampled"], 3, 1)).all()


def test_list_command_reads_and_writes_nothing(monkeypatch, capsys):
    """Lệnh list không đọc dữ liệu, không tạo Runner, không cần commit và không ghi file."""
    def forbidden(*args, **kwargs):
        raise AssertionError("Lệnh list không được gọi hàm này.")

    monkeypatch.setattr(script, "load_clean", forbidden)
    monkeypatch.setattr(script, "make_runner", forbidden)
    monkeypatch.setattr(script.experiment, "Runner", forbidden)
    monkeypatch.setattr(ex, "get_git_commit", forbidden)
    monkeypatch.setattr(pd.DataFrame, "to_csv", forbidden)
    folders = (settings.RESULTS_DIR, settings.PREDICTIONS_DIR)
    before = {path: sorted(path.rglob("*")) if path.exists() else [] for path in folders}
    stamps = {item: item.stat().st_mtime_ns for items in before.values() for item in items}

    script.main(["list"])
    out = capsys.readouterr().out
    assert "16 cấu hình" in out and "bộ dự phòng" in out
    after = {path: sorted(path.rglob("*")) if path.exists() else [] for path in folders}
    assert after == before
    assert all(item.stat().st_mtime_ns == stamp for item, stamp in stamps.items())


# ------------------------------------------------------------ Chạy và ghi
def test_baseline_then_tune_in_declared_order(make_runner):
    runner = make_runner()
    run = rex.run_baseline(runner)
    assert (run.config_no, run.stage, run.change, run.seed) == (1, "baseline", "mốc", 42)
    candidates = rex.run_tune(runner)
    assert [run.config_no for run in candidates] == list(range(1, 17))
    assert runner.fit.calls == [(trial_of(n), 42) for n in range(1, 17)]
    assert len(runner.tried_configs()) == 16
    assert all(run.decision == "" and run.compared_with is None for run in runner.runs())


def test_tune_needs_baseline(make_runner):
    runner = make_runner()
    with pytest.raises(ex.StepError, match="baseline"):
        rex.run_tune(runner)
    assert runner.fit.calls == []


def test_config_out_of_order_is_rejected(make_runner):
    """Nếu một cấu hình đã được ghi với số thứ tự khác khai báo thì dừng."""
    runner = make_runner()
    runner.run(trial_of(2), stage="baseline", change="mốc")    # ghi #2 trước #1
    with pytest.raises(ex.StepError):
        rex.run_baseline(runner)


def test_recorded_results_are_reused(make_runner):
    runner = make_runner()
    rex.run_baseline(runner)
    rex.run_baseline(runner)
    assert len(runner.fit.calls) == 1
    rex.run_tune(runner)
    n_rows = len(runner.rows("run"))
    rex.run_tune(runner)                                      # chạy lại script: không train lại
    rex.run_baseline(runner, train=False)
    assert len(runner.fit.calls) == 16 and len(runner.rows("run")) == n_rows == 16

    # Runner mới (như khi chạy lại script) cũng đọc lại kết quả đã ghi
    again = make_runner()
    assert len(rex.run_tune(again, train=False)) == 16 and again.fit.calls == []


def test_seventeenth_config_is_blocked(make_runner):
    runner = make_runner()
    rex.run_baseline(runner)
    rex.run_tune(runner)
    results = runner.cfg.RESULTS_DIR
    before = {name: (results / name).read_bytes() for name in files(results)}
    extra = {**trial_of(1), "max_depth": 3}
    with pytest.raises(ex.BudgetError, match="16"):
        runner.run(extra, stage="tune", change="cấu hình thêm")
    assert len(runner.fit.calls) == 16
    assert {name: (results / name).read_bytes() for name in files(results)} == before


@pytest.mark.parametrize("commit", ["abc123-dirty", "unknown"])
def test_dirty_code_is_rejected(make_runner, git_commit, commit):
    git_commit["value"] = commit
    runner = make_runner()
    with pytest.raises(ex.StepError, match="commit"):
        rex.run_baseline(runner)
    assert runner.fit.calls == [] and files(runner.cfg.RESULTS_DIR) == []


def test_only_train_and_val_windows(make_runner, monkeypatch):
    """Không tạo cửa sổ cho test, và chỉ đánh giá trên val."""
    windows, splits = [], []
    make_windows, evaluate = ex.make_windows, ex.evaluate

    def spy_windows(clean, days, *args, **kwargs):
        windows.append(pd.DatetimeIndex(days))
        return make_windows(clean, days, *args, **kwargs)

    def spy_evaluate(pred, split, *args, **kwargs):
        splits.append((split, kwargs.get("allow_test", False)))
        return evaluate(pred, split, *args, **kwargs)

    monkeypatch.setattr(ex, "make_windows", spy_windows)
    monkeypatch.setattr(ex, "evaluate", spy_evaluate)
    runner = make_runner(errors({7: 4.0}))
    rex.run_baseline(runner)
    rex.run_tune(runner)
    rex.run_final(runner, fake_explain)
    assert len(windows) == 2
    assert all(days.max() < TOY_SPLITS["test"][0] for days in windows)
    assert splits and set(splits) == {("val", False)}


def test_b_code_never_mentions_allow_test():
    for module in (rex, script, rcfg):
        assert "allow_test" not in inspect.getsource(module)


# ---------------------------------------------------------- Cấu hình cuối
def test_file_names(make_runner):
    assert (rcfg.RUNS_FILE, rcfg.IMPORTANCE_FILE) == ("xgb-raw_runs.csv", "xgb-raw_importance.csv")
    runner = make_runner(errors({7: 4.0}))
    assert runner.results_path.name == "xgb-raw.csv" and runner.runs_path.name == "xgb-raw_runs.csv"
    rex.run_baseline(runner)
    assert files(runner.cfg.RESULTS_DIR) == ["xgb-raw.csv", "xgb-raw_runs.csv"]
    rex.run_tune(runner)
    assert files(runner.cfg.PREDICTIONS_DIR) == []            # tune không lưu dự báo
    rex.run_final(runner, fake_explain)
    assert files(runner.cfg.RESULTS_DIR) == ["xgb-raw.csv", "xgb-raw_importance.csv", "xgb-raw_runs.csv"]
    assert files(runner.cfg.PREDICTIONS_DIR) == [f"xgb-raw_val_seed{seed}.csv" for seed in (42, 43, 44)]
    saved = pd.read_csv(runner.results_path)
    assert set(saved["model"]) == {"xgb-raw"} and saved["test_mape"].isna().all()


def test_final_not_sampled_uses_one_seed(make_runner):
    """Cấu hình #11 (không lấy mẫu) tốt nhất, không có cấu hình sát nhau: chỉ seed 42."""
    runner = make_runner(errors({11: 4.0, 7: 4.2}))
    rex.run_baseline(runner)
    rex.run_tune(runner)
    final_models = dict(settings.FINAL_MODELS)
    runs, reason, importance = rex.run_final(runner, fake_explain)
    assert [(run.config_no, run.seed) for run in runs] == [(11, 42)] and "không có" in reason
    assert [run.stage for run in runner.runs()].count("seed") == 0
    assert files(runner.cfg.PREDICTIONS_DIR) == ["xgb-raw_val_seed42.csv"]
    assert list(importance.columns) == rcfg.IMPORTANCE_COLS and list(importance["seed"]) == [42]
    (final,) = runner.rows("final")
    assert int(final["config_no"]) == 11 and final["change"] == "seeds: 42"
    assert settings.FINAL_MODELS == final_models              # script không tự chốt model


def test_final_sampled_uses_three_seeds(make_runner):
    """Cấu hình #7 (có lấy mẫu) tốt nhất: chạy thêm seed 43, 44, không tính thêm cấu hình."""
    shifts = {(7, 43): 0.3, (7, 44): -0.3}
    runner = make_runner(errors({7: 4.0, 11: 4.2}, shifts=shifts))
    rex.run_baseline(runner)
    rex.run_tune(runner)
    runs, reason, importance = rex.run_final(runner, fake_explain)
    assert [(run.config_no, run.seed) for run in runs] == [(7, 42), (7, 43), (7, 44)]
    assert [run.mape for run in runs] == pytest.approx([4.0, 4.3, 3.7])
    assert len(runner.tried_configs()) == 16

    pred = load_predictions(runner.cfg.PREDICTIONS_DIR / "xgb-raw_val_seed43.csv")
    np.testing.assert_allclose(pred["y_pred"], pred["y_true"] * 1.043)
    assert list(importance["value"]) == pytest.approx([4.0, 4.3, 3.7])
    saved = pd.read_csv(runner.cfg.RESULTS_DIR / "xgb-raw_importance.csv")
    assert list(saved.columns) == rcfg.IMPORTANCE_COLS and len(saved) == 3

    n_rows, n_calls = len(runner.rows("run")), len(runner.fit.calls)
    rex.run_final(runner, fake_explain)                       # chạy lại: không thêm dòng
    assert len(runner.rows("run")) == n_rows and len(runner.rows("final")) == 1
    assert len(runner.fit.calls) == n_calls + 3               # chỉ train lại để lưu dự báo


def test_final_close_configs_use_mean_of_seeds(make_runner):
    """#7 (lấy mẫu) và #11 (không lấy mẫu) sát nhau; trung bình 3 seed của #7 kém hơn #11."""
    shifts = {(7, 43): 0.10, (7, 44): 0.10}
    runner = make_runner(errors({7: 4.00, 11: 4.02}, shifts=shifts))
    rex.run_baseline(runner)
    rex.run_tune(runner)
    runs, reason, _ = rex.run_final(runner, fake_explain)
    assert [(run.config_no, run.seed) for run in runs] == [(11, 42)]
    assert "sát nhau" in reason and "#7, #11" in reason
    extra = [(run.config_no, run.seed) for run in runner.runs() if run.stage == "seed"]
    assert extra == [(7, 43), (7, 44)]
    assert files(runner.cfg.PREDICTIONS_DIR) == ["xgb-raw_val_seed42.csv"]


def test_final_needs_all_16_configs(make_runner):
    runner = make_runner()
    rex.run_baseline(runner)
    with pytest.raises(ex.StepError):
        rex.run_final(runner, fake_explain)
    assert files(runner.cfg.PREDICTIONS_DIR) == []


def test_final_rejects_dirty_code(make_runner, git_commit):
    runner = make_runner(errors({7: 4.0}))
    rex.run_baseline(runner)
    rex.run_tune(runner)
    git_commit["value"] = "abc123-dirty"
    with pytest.raises(ex.StepError, match="commit"):
        rex.run_final(runner, fake_explain)
    assert files(runner.cfg.PREDICTIONS_DIR) == [] and runner.rows("final") == []


# ------------------------------------------------------------------ Script
def test_script_runs_the_requested_step(tmp_path, monkeypatch, capsys):
    """Script chạy đúng lệnh, và dừng trước khi train nếu code chưa commit."""
    runner = ex.Runner(make_toy_load(), None, make_toy_cfg(tmp_path), rcfg)
    monkeypatch.setattr(script, "make_runner", lambda: runner)
    called = []
    monkeypatch.setattr(script.experiment, "run_baseline", lambda r: called.append(("baseline", r)))
    monkeypatch.setattr(script.experiment, "run_tune", lambda r: called.append(("tune", r)))
    monkeypatch.setattr(script, "print_final", lambda r: called.append(("final", r)))

    for commit in ("abc123-dirty", "unknown"):
        monkeypatch.setattr(ex, "get_git_commit", lambda *args, c=commit: c)
        for command in ("baseline", "tune", "final"):
            with pytest.raises(ex.StepError, match="commit"):
                script.main([command])
    assert called == []

    monkeypatch.setattr(ex, "get_git_commit", lambda *args: "abc123")
    for command in ("baseline", "tune", "final"):
        script.main([command])
    assert called == [("baseline", runner), ("tune", runner), ("final", runner)]
    assert "0/16" in capsys.readouterr().out
    for command in ("test", "curve", "ablation"):
        with pytest.raises(SystemExit):
            script.main([command])
