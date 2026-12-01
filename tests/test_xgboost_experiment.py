"""Test luật ablation, ngân sách, ghi kết quả và chọn cấu hình cuối của model A.

Dùng hàm train giả trên dữ liệu giả, nên không cần xgboost và không có kết quả thật nào.
"""

import itertools
import json

import numpy as np
import pandas as pd
import pytest
from xgb_testing import FakeFit, make_toy_cfg, make_toy_load, make_xcfg

from config import settings
from config import xgb_settings as xcfg
from src import evaluate as evaluate_module
from src.evaluate import load_all_results, load_predictions
from src.make_samples import make_windows
from src.pipelines import xgboost_experiment as ex

REASON = "Lý do thử nghiệm"
FLAGS = set(settings.CAL_FLAG_COLS)
TREND = {"trend_d1_vs_prev6", "diff_24_168"}
NEIGHBORS = {"add": ["load_d1_h_minus1", "load_d1_h_plus1"], "reason": REASON}
PEAK_HOUR = {"add": ["peak_hour_d1"], "reason": REASON}
RANGE = {"add": ["range_d1"], "reason": REASON}


# ------------------------------------------------------------------------- Luật
def decide_mape(rule, old, new):
    """Áp luật chỉ dùng overall MAPE."""
    return ex.decide(rule, (old, 9.0), (new, 9.0))


def test_threshold_constants():
    assert (xcfg.MAPE_THRESHOLD, xcfg.MAPE_TOL) == (0.05, 1e-9)
    # Hiệu số thực có thể lệch về cả hai phía của 0,05, vì vậy cần sai số 1e-9
    assert 5.00 - 4.95 < 0.05 < 3.06 - 3.01


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (5.00, 4.95, "keep"),              # giảm đúng 0,05
        (5.00, 4.951, "drop"),
        (5.00, 4.949, "keep"),
        (5.00, 4.95 + 1e-8, "drop"),       # thiếu hơn 1e-9
        (5.00, 5.00, "drop"),
        (5.00, 5.10, "drop"),
    ],
)
def test_improve_rule(old, new, expected):
    assert decide_mape(xcfg.RULE_IMPROVE, old, new) == expected


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (4.95, 5.00, "keep"),              # tăng đúng 0,05
        (3.01, 3.06, "keep"),               # tăng đúng 0,05, nhưng hiệu số thực lớn hơn 0,05
        (4.90, 4.95, "keep"),
        (4.95, 5.001, "drop"),
        (4.95, 5.00 + 1e-8, "drop"),
        (5.00, 5.00, "keep"),
        (5.00, 4.50, "keep"),
    ],
)
def test_not_worse_rule(old, new, expected):
    assert decide_mape(xcfg.RULE_NOT_WORSE, old, new) == expected


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ((5.0, 8.0), (5.0, 7.9), "keep"),              # overall bằng nhau vẫn đạt điều kiện 1
        ((5.0, 8.0), (4.999, 7.999), "keep"),          # không dùng ngưỡng 0,05
        ((5.0, 8.0), (5.0, 8.0), "drop"),              # special_days phải giảm
        ((5.0, 8.0), (4.0, 8.0), "drop"),
        ((5.0, 8.0), (5.0 + 1e-12, 7.0), "drop"),      # không dùng sai số
        ((5.0, 8.0), (4.0, 8.1), "drop"),
    ],
)
def test_flags_rule(old, new, expected):
    assert ex.decide(xcfg.RULE_FLAGS, old, new) == expected


def test_decide_rejects_bad_input():
    with pytest.raises(ValueError, match="luật"):
        decide_mape("khac", 5.0, 5.0)
    with pytest.raises(ValueError, match="hữu hạn"):
        decide_mape(xcfg.RULE_IMPROVE, 5.0, np.nan)


# --------------------------------------------------------------------- Cấu hình
def test_fixed_parameters():
    assert xcfg.BASE_PARAMS == {
        "loss": "reg:squarederror", "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1,
        "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0, "gamma": 0.0,
        "reg_alpha": 0.0, "tree_method": "hist", "max_bin": 256, "device": "cpu", "nthread": 8,
        "max_trees": 10_000, "early_stopping_rounds": 200,
    }
    assert xcfg.EVAL_METRICS == {"reg:squarederror": "rmse", "reg:absoluteerror": "mae"}
    trial = ex.baseline_trial()
    assert trial["features"] == xcfg.BASE_FEATURES and trial["target"] == "y"
    assert "seed" not in trial and len(trial) == 2 + len(xcfg.BASE_PARAMS)


def test_ablation_steps_follow_docs():
    described = [(ex.describe_change(step), step["rule"]) for step in xcfg.ABLATION_STEPS]
    assert described == [
        ("target: y_over_m1", "improve"),
        (f"add: {', '.join(settings.CAL_FLAG_COLS)}", "flags"),
        ("add: trend_d1_vs_prev6, diff_24_168", "improve"),
        ("remove: lag_168", "not_worse"),
    ]


def test_tune_sets_match_declared_random_draw():
    grid = list(itertools.product(*xcfg.TUNE_SPACE.values()))
    base = tuple(xcfg.BASE_PARAMS[name] for name in xcfg.TUNE_SPACE)
    assert len(grid) == 864 and base in grid
    grid.remove(base)

    rng = np.random.default_rng(42)
    main = [int(i) for i in rng.choice(863, size=6, replace=False)]
    rest = [i for i in range(863) if i not in main]
    assert tuple(grid[i] for i in main) == xcfg.TUNE_PARAM_SETS
    assert grid[rest[int(rng.choice(857))]] == xcfg.TUNE_SPARE_SET


def test_budget_adds_up_to_20():
    n_fixed = 1 + len(xcfg.ABLATION_STEPS) + 1           # mốc, ablation, đổi loss
    n_tune = len(xcfg.TUNE_PARAM_SETS) * len(xcfg.LOSSES)
    assert n_fixed + xcfg.MAX_OBSERVED_CHANGES + n_tune == xcfg.MAX_CONFIGS == 20
    assert xcfg.OBSERVED_CHANGES is None or len(xcfg.OBSERVED_CHANGES) <= 2


def test_apply_change_keeps_canonical_order():
    base = ex.baseline_trial()
    trial = ex.apply_change(base, {"add": ["diff_24_168", "is_dec24"]})
    assert trial["features"] == xcfg.BASE_FEATURES + ["is_dec24", "diff_24_168"]
    trial = ex.apply_change(trial, {"remove": ["lag_168"]})
    assert "lag_168" not in trial["features"] and "diff_24_168" in trial["features"]
    assert ex.apply_change(base, {"target": "y_over_m1"})["target"] == "y_over_m1"
    assert base == ex.baseline_trial()                   # không sửa cấu hình cũ


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"add": ["diff_24_168"], "remove": ["lag_168"]},
        {"add": ["lag_24"]},                             # đã có
        {"add": ["lag_364"]},
        {"add": []},
        {"add": ["diff_24_168", "diff_24_168"]},
        {"remove": ["diff_24_168"]},                     # không có
        {"target": "y"},                                 # không đổi gì
        {"target": "log_y"},
    ],
)
def test_apply_change_rejects_invalid_changes(change):
    with pytest.raises(ValueError):
        ex.apply_change(ex.baseline_trial(), change)


# ---------------------------------------------------------------- Luồng chạy giả
def toy_error(trial, seed):
    """Sai số giả (%): giữ y/M(1), nhóm cờ và việc bỏ lag_168; bỏ nhóm xu hướng."""
    names = set(trial["features"])
    error = 5.0
    error -= 0.2 if trial["target"] == "y_over_m1" else 0.0
    error -= 0.01 if FLAGS <= names else 0.0             # dưới ngưỡng 0,05 nhưng vẫn giữ
    error -= 0.03 if TREND & names else 0.0              # dưới ngưỡng 0,05 nên bỏ
    error += 0.04 if "lag_168" not in names else 0.0     # tăng không quá 0,05 nên vẫn bỏ cột
    error += 0.1 if trial["loss"] == "reg:absoluteerror" else 0.0
    error += 0.01 * trial["max_depth"] + trial["reg_lambda"] / 1000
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
    """Tạo Runner dùng chung thư mục tạm, để mô phỏng việc chạy lại script."""
    clean, cfg = make_toy_load(), make_toy_cfg(tmp_path)

    def build(error=toy_error, **overrides):
        fit = FakeFit(error)
        return ex.Runner(clean, fit, cfg, make_xcfg(**({"OBSERVED_CHANGES": ()} | overrides)))

    return build


def read_csv(runner, name):
    return pd.read_csv(runner.cfg.RESULTS_DIR / name, keep_default_na=False)


def run_all(runner):
    """Chạy mọi bước trước final."""
    ex.run_baseline(runner)
    ex.run_ablation(runner)
    ex.run_observed(runner)
    return ex.run_tune(runner)


def test_ablation_is_cumulative(make_runner):
    runner = make_runner()
    ex.run_baseline(runner)
    held = ex.run_ablation(runner)
    table = ex.runs_table(runner)
    assert list(table["decision"]) == ["", "keep", "keep", "drop", "keep"]
    assert list(table["config_no"]) == [1, 2, 3, 4, 5]
    # Bước 4 so với #3, vì #4 (nhóm xu hướng) đã bị bỏ
    assert list(table["compared_with"].fillna(0)) == [0, 1, 2, 3, 3]
    assert held.config_no == 5 and held.trial["target"] == "y_over_m1"
    assert FLAGS <= set(held.trial["features"])
    assert not (TREND | {"lag_168"}) & set(held.trial["features"])


def test_flags_group_is_dropped_by_its_own_rule(make_runner):
    """Nhóm cờ làm MAPE tăng rất ít thì vẫn bị bỏ, và các bước sau không có nhóm cờ."""
    def error(trial, seed):
        return toy_error(trial, seed) + (0.011 if FLAGS & set(trial["features"]) else 0)

    runner = make_runner(error)
    ex.run_baseline(runner)
    held = ex.run_ablation(runner)
    assert [run.decision for run in runner.runs()][2] == "drop"
    assert not FLAGS & set(held.trial["features"])


def test_flags_rule_uses_special_days_from_evaluate(make_runner):
    """Cờ chỉ giảm sai số ở ngày thường: overall giảm nhưng special_days tăng thì phải bỏ."""
    class SpecialFit(FakeFit):
        def __call__(self, trial, train, val, seed):
            result = super().__call__(trial, train, val, seed)
            if FLAGS <= set(trial["features"]):
                days = pd.DatetimeIndex(val.target_index[:, 0])
                special = days.isin(pd.to_datetime(["2020-02-17", "2020-02-18"]))
                factor = np.where(special, 1.08, 1.01)[:, None]
                result.y_pred = val.y * factor
            return result

    runner = make_runner()
    runner.fit = SpecialFit(toy_error)
    ex.run_baseline(runner)
    ex.run_ablation(runner)
    ratio, flags = runner.runs()[1:3]
    assert flags.mape < ratio.mape and flags.special == pytest.approx(8.0)
    assert flags.decision == "drop"


def test_steps_must_run_in_order(make_runner):
    runner = make_runner()
    for step in (ex.run_ablation, ex.make_val_report, ex.run_observed, ex.run_tune):
        with pytest.raises(ex.StepError, match="baseline"):
            step(runner)
    ex.run_baseline(runner)
    with pytest.raises(ex.StepError, match="ablation_1"):
        ex.run_observed(runner)
    ex.run_ablation(runner)
    with pytest.raises(ex.StepError, match="observe"):
        ex.run_tune(runner)
    ex.run_observed(runner)
    with pytest.raises(ex.StepError, match="loss"):
        ex.run_final(runner, explain=None)
    assert len(runner.fit.calls) == 5                    # các bước bị chặn không train gì


def test_rerun_reuses_results(make_runner):
    first = make_runner()
    run_all(first)
    files = {path: path.read_bytes() for path in first.cfg.RESULTS_DIR.iterdir()}
    second = make_runner()                               # như khi chạy lại script
    candidates = run_all(second)
    assert second.fit.calls == []
    assert files == {path: path.read_bytes() for path in first.cfg.RESULTS_DIR.iterdir()}
    assert candidates == run_all(first)


def test_results_files(make_runner):
    runner = make_runner()
    run_all(runner)
    results, runs = read_csv(runner, "xgb.csv"), read_csv(runner, "xgb_runs.csv")
    assert list(runs.columns) == xcfg.RUN_COLS
    assert list(results["n_configs"]) == list(range(1, 21))
    assert (results["seed"] == 42).all() and (results["git_commit"] == "abc123").all()
    assert (results[["test_mape", "test_mae", "test_rmse", "test_mape_2017"]] == "").all(axis=None)

    trained = runs[runs["kind"] == "run"]
    assert list(trained["config"]) == list(results["config"])
    np.testing.assert_allclose(trained["val_mape"].astype(float), results["val_mape"], rtol=1e-15)
    config = json.loads(results["config"][0])
    assert config == ex.baseline_trial() and results["loss"][0] == config["loss"]
    # load_all_results chỉ đọc results/<model>.csv, không đọc các file xgb_*.csv
    assert len(load_all_results(cfg=runner.cfg)) == 20


def test_runs_file_is_append_only(make_runner):
    runner = make_runner()
    ex.run_baseline(runner)
    before = runner.runs_path.read_bytes()
    ex.run_ablation(runner)
    assert runner.runs_path.read_bytes().startswith(before)
    runner.runs_path.write_bytes(b"sai,header\n" + before)
    with pytest.raises(ValueError, match="Header"):
        runner.runs()


def test_tampered_decision_is_detected(make_runner):
    runner = make_runner()
    ex.run_baseline(runner)
    ex.run_ablation(runner)
    text = runner.runs_path.read_text(encoding="utf-8")
    runner.runs_path.write_text(text.replace(",drop,", ",keep,"), encoding="utf-8")
    with pytest.raises(ex.StepError, match="đã ghi"):
        ex.run_ablation(runner)


# --------------------------------------------------------- Commit và ngân sách
@pytest.mark.parametrize("commit", ["abc123-dirty", "unknown"])
def test_run_requires_committed_code(make_runner, git_commit, commit):
    git_commit["value"] = commit
    runner = make_runner()
    with pytest.raises(ex.StepError, match="commit"):
        ex.run_baseline(runner)
    assert runner.fit.calls == [] and not runner.cfg.RESULTS_DIR.exists()


def test_result_is_not_saved_if_code_changes_while_training(make_runner, git_commit):
    def error(trial, seed):
        git_commit["value"] = "abc123-dirty"
        return 5.0

    runner = make_runner(error)
    with pytest.raises(ex.StepError, match="commit"):
        ex.run_baseline(runner)
    assert not runner.cfg.RESULTS_DIR.exists()


def test_config_21_is_blocked_but_new_seed_is_not(make_runner):
    runner = make_runner()
    run_all(runner)
    n_calls = len(runner.fit.calls)
    trial = {**ex.baseline_trial(), "max_depth": 3}
    with pytest.raises(ex.BudgetError):
        runner.run(trial, stage="tune", change="cấu hình 21")
    assert len(runner.fit.calls) == n_calls and len(runner.tried_configs()) == 20

    run = runner.run(ex.baseline_trial(), stage="seed", change="seed 43", seed=43)
    assert run.config_no == 1 and len(runner.tried_configs()) == 20
    assert read_csv(runner, "xgb.csv")["n_configs"].iloc[-1] == 20


def test_same_config_cannot_be_used_in_two_steps(make_runner):
    runner = make_runner()
    ex.run_baseline(runner)
    with pytest.raises(ex.StepError, match="hai bước"):
        runner.run(ex.baseline_trial(), stage="tune", change="khác")
    assert len(runner.fit.calls) == 1


def test_new_run_version_reruns_without_using_more_budget(make_runner):
    old = make_runner()
    ex.run_baseline(old)
    ex.run_ablation(old)
    before = old.runs_path.read_bytes()

    version_2 = {"RUN_VERSION": 2, "RERUN_REASONS": {2: "Sửa lỗi X"}}
    new = make_runner(lambda trial, seed: toy_error(trial, seed) + 1, **version_2)
    with pytest.raises(ex.StepError, match="baseline"):  # không dùng kết quả của phiên bản cũ
        ex.run_ablation(new)
    ex.run_baseline(new)
    held = ex.run_ablation(new)
    assert len(new.fit.calls) == 5 and len(new.tried_configs()) == 5
    assert held.config_no == 5 and held.mape == pytest.approx(toy_error(held.trial, 42) + 1)
    assert new.runs_path.read_bytes().startswith(before)     # dòng cũ được giữ nguyên
    runs = read_csv(new, "xgb_runs.csv")
    assert list(runs["reason"]) == [""] * 5 + ["Sửa lỗi X"] * 5
    assert list(read_csv(new, "xgb.csv")["n_configs"]) == [1, 2, 3, 4, 5] + [5] * 5


@pytest.mark.parametrize("reasons", [{}, {2: ""}, {3: "lý do"}])
def test_new_run_version_needs_a_reason(make_runner, reasons):
    with pytest.raises(ValueError, match="RERUN_REASONS"):
        make_runner(RUN_VERSION=2, RERUN_REASONS=reasons)


# ------------------------------------------------------- Thay đổi do quan sát
def observed_runner(make_runner, changes, error=toy_error):
    """Runner đã chạy xong ablation, với danh sách thay đổi do quan sát cho trước."""
    runner = make_runner(error, OBSERVED_CHANGES=changes)
    ex.run_baseline(runner)
    ex.run_ablation(runner)
    return runner


def test_observed_changes_must_be_decided_first(make_runner):
    runner = observed_runner(make_runner, None)
    for step in (ex.run_observed, ex.run_tune):
        with pytest.raises(ex.StepError, match="OBSERVED_CHANGES"):
            step(runner)


def test_reason_is_written_before_training(make_runner):
    plans_seen = []
    changes = (NEIGHBORS, RANGE | {"reason": "Khác"})

    def error(trial, seed):
        if {"load_d1_h_plus1", "range_d1"} & set(trial["features"]):
            plans_seen.append([(row["change"], row["reason"]) for row in runner.rows("plan")])
        return toy_error(trial, seed)

    runner = observed_runner(make_runner, changes, error)
    ex.run_observed(runner)
    expected = [("add: load_d1_h_minus1, load_d1_h_plus1", REASON), ("add: range_d1", "Khác")]
    assert plans_seen == [expected, expected]            # đủ cả hai lý do trước lần chạy đầu


@pytest.mark.parametrize(
    ("first_gain", "decisions", "compared_with"),
    [
        (0.04, ["drop", "keep"], [5, 5]),              # giảm chưa đủ 0,05 nên bị bỏ
        (0.06, ["keep", "keep"], [5, 6]),              # được giữ, thay đổi sau so với #6
    ],
)
def test_observed_changes_use_threshold_and_accumulate(
    make_runner, first_gain, decisions, compared_with
):
    def error(trial, seed):
        names = set(trial["features"])
        error = toy_error(trial, seed) - (first_gain if "load_d1_h_plus1" in names else 0)
        return error - (0.06 if "range_d1" in names else 0)

    runner = observed_runner(make_runner, (NEIGHBORS, RANGE), error)
    held = ex.run_observed(runner)
    assert [run.decision for run in runner.runs()[-2:]] == decisions
    assert [run.compared_with for run in runner.runs()[-2:]] == compared_with
    names = set(held.trial["features"])
    assert held.config_no == 7 and "range_d1" in names
    assert (set(NEIGHBORS["add"]) <= names) == (decisions[0] == "keep")


def test_observed_changes_can_rerun_in_new_version(make_runner):
    """Chạy lại do lỗi code: các thay đổi đã thử ở phiên bản cũ vẫn chạy lại được."""
    old = observed_runner(make_runner, (PEAK_HOUR,))
    ex.run_observed(old)
    new = make_runner(
        OBSERVED_CHANGES=(PEAK_HOUR,), RUN_VERSION=2, RERUN_REASONS={2: "Sửa lỗi X"}
    )
    ex.run_baseline(new)
    ex.run_ablation(new)
    ex.run_observed(new)
    assert len(new.rows("plan")) == 1 and new.runs()[-1].config_no == 6
    assert len(new.fit.calls) == len(new.tried_configs()) == 6


def test_plan_cannot_change_after_it_is_written(make_runner):
    runner = observed_runner(make_runner, ())
    ex.run_observed(runner)
    (row,) = runner.rows("plan")
    assert (row["change"], row["reason"]) == (ex.NO_OBSERVED, ex.NO_OBSERVED_REASON)
    changed = make_runner(OBSERVED_CHANGES=(RANGE,))
    with pytest.raises(ex.StepError, match="khác danh sách"):
        ex.run_observed(changed)


@pytest.mark.parametrize(
    "changes",
    [
        (NEIGHBORS, PEAK_HOUR, RANGE),                   # quá 2 thay đổi
        ({"add": ["range_d1"]},),                        # thiếu lý do
        (RANGE | {"reason": " "},),
        (RANGE | {"remove": ["max_d1"]},),
        ({"target": "y", "reason": REASON},),
        ({"remove": ["max_d1"], "reason": REASON},),     # không được bỏ feature
        ({"add": ["load_d1_h_minus1"], "reason": REASON},),              # tách ứng viên 1
        ({"add": ["peak_hour_d1", "range_d1"], "reason": REASON},),      # gộp hai ứng viên
        ({"add": ["diff_24_168"], "reason": REASON},),   # ngoài danh sách
        ({"add": ["is_dec24"], "reason": REASON},),
        ({"add": [], "reason": REASON},),
        (RANGE, RANGE | {"reason": "Khác"}),             # lặp lại
    ],
)
def test_invalid_observed_changes_are_rejected_before_writing(make_runner, changes):
    runner = observed_runner(make_runner, changes)
    with pytest.raises(ValueError):
        ex.run_observed(runner)
    assert runner.rows("plan") == [] and len(runner.fit.calls) == 5


# ------------------------------------------------------------ Bảng sai số, tune
def test_val_report(make_runner):
    runner = observed_runner(make_runner, None)
    held, report = ex.make_val_report(runner)
    assert held.config_no == 5
    assert set(report["group"]) == set(xcfg.VAL_ERROR_GROUPS)
    assert (report["group"] == "hour").sum() == 24
    saved = read_csv(runner, "xgb_val_errors.csv")
    assert (saved["config_no"] == 5).all() and len(saved) == len(report)
    assert len(runner.runs()) == len(read_csv(runner, "xgb.csv")) == 5   # không thêm dòng


def test_refit_must_match_recorded_mape(make_runner):
    observed_runner(make_runner, None)
    changed = make_runner(lambda trial, seed: toy_error(trial, seed) + 1e-4)
    with pytest.raises(ex.StepError, match="Train lại"):
        ex.make_val_report(changed)
    assert not (changed.cfg.RESULTS_DIR / "xgb_val_errors.csv").exists()


@pytest.mark.parametrize(
    ("changes", "spare_losses"),
    [
        ((), ["reg:squarederror", "reg:absoluteerror"]),
        ((RANGE,), ["reg:squarederror"]),                # loss của ứng viên tốt nhất
        ((PEAK_HOUR, RANGE), []),                        # bỏ PEAK_HOUR, giữ RANGE
    ],
)
def test_tune_always_uses_20_configs(make_runner, changes, spare_losses):
    def error(trial, seed):
        return toy_error(trial, seed) - (0.1 if "range_d1" in trial["features"] else 0)

    runner = observed_runner(make_runner, changes, error)
    held = ex.run_observed(runner)
    assert ("range_d1" in held.trial["features"]) == (RANGE in changes)
    assert "peak_hour_d1" not in held.trial["features"]
    candidates = ex.run_tune(runner)
    assert len(runner.tried_configs()) == 20
    assert candidates[0] == held
    assert candidates[1].trial == {**held.trial, "loss": "reg:absoluteerror"}
    assert len(candidates) == 1 + 1 + 12 + len(spare_losses)
    # Mọi ứng viên dùng đúng feature và target đã chốt
    assert all(c.trial["features"] == held.trial["features"] for c in candidates)
    assert all(c.trial["target"] == held.trial["target"] for c in candidates)

    tuned = [tuple(c.trial[name] for name in xcfg.TUNE_SPACE) for c in candidates[2:14]]
    assert tuned == [values for values in xcfg.TUNE_PARAM_SETS for _ in range(2)]
    assert [c.trial["loss"] for c in candidates[2:14]] == list(xcfg.LOSSES) * 6
    spare = candidates[14:]
    assert [c.trial["loss"] for c in spare] == spare_losses
    assert all(tuple(c.trial[n] for n in xcfg.TUNE_SPACE) == xcfg.TUNE_SPARE_SET for c in spare)


def test_single_spare_config_follows_best_loss(make_runner):
    def error(trial, seed):
        return toy_error(trial, seed) - (0.5 if trial["loss"] == "reg:absoluteerror" else 0)

    runner = observed_runner(make_runner, (PEAK_HOUR,), error)
    ex.run_observed(runner)
    assert ex.run_tune(runner)[-1].trial["loss"] == "reg:absoluteerror"


# ---------------------------------------------------------------- Cấu hình cuối
def make_run(config_no, mape, sampled=False):
    trial = {**ex.baseline_trial(), "subsample": 0.85 if sampled else 1.0}
    return ex.Run(config_no, "tune", "", None, trial, 42, mape, 8.0, 10, False, "")


def close_numbers(mapes):
    runs = [make_run(number, mape) for number, mape in enumerate(mapes, start=1)]
    return [run.config_no for run in ex.close_candidates(runs)]


def test_close_candidates():
    assert close_numbers([5.0, 4.95]) == [2, 1]                  # cách đúng 0,05
    assert close_numbers([3.06, 3.01]) == [2, 1]                  # như trên, hiệu số thực lớn hơn 0,05
    assert close_numbers([5.0, 4.949]) == [2]
    assert close_numbers([4.95, 5.00 + 1e-8]) == [1]             # quá ngưỡng hơn 1e-9
    assert close_numbers([4.83, 4.82, 4.81, 4.80]) == [4, 3, 2]  # tối đa 3
    assert close_numbers([4.8, 4.8]) == [1, 2]                   # bằng nhau: thử trước


def test_is_sampled():
    base = ex.baseline_trial()
    assert not ex.is_sampled(base)
    assert ex.is_sampled({**base, "subsample": 0.85})
    assert ex.is_sampled({**base, "colsample_bytree": 0.8})


def fake_explain(fit, val, target, score):
    """Bảng importance giả; score của chính dự báo phải là overall MAPE."""
    row = {"method": "fake", "unit": target, "level": "overall", "level_value": "all"}
    return pd.DataFrame([{**row, "name": "x", "repeat": 0, "value": score(fit.y_pred)}])


def tune_error(values, seed_shift):
    """Sai số giả: mặc định 6%; `values` gán sai số cho (max_depth, colsample, loss)."""
    def error(trial, seed):
        key = (trial["max_depth"], trial["colsample_bytree"], trial["loss"])
        base = values.get(key, 6.0) if trial["learning_rate"] == 0.02 else 6.0
        return base + seed_shift.get((key, seed), 0.0)

    return error


SAMPLED = (4, 0.8, "reg:squarederror")                   # bộ 6, có lấy mẫu cột
NOT_SAMPLED = (10, 1.0, "reg:squarederror")              # bộ 5, không lấy mẫu


def test_final_uses_mean_of_three_seeds(make_runner):
    """Seed 42 của cấu hình có lấy mẫu tốt nhất, nhưng trung bình 3 seed kém hơn."""
    shifts = {(SAMPLED, 43): 0.10, (SAMPLED, 44): 0.10}
    runner = make_runner(tune_error({SAMPLED: 4.00, NOT_SAMPLED: 4.02}, shifts))
    run_all(runner)
    runs, reason, _ = ex.run_final(runner, fake_explain)
    assert runs[0].trial["max_depth"] == 10 and [run.seed for run in runs] == [42]
    assert "sát nhau" in reason
    # Chỉ cấu hình có lấy mẫu chạy thêm seed 43, 44, và không tính thêm cấu hình
    extra = [run for run in runner.runs() if run.stage == "seed"]
    assert [run.seed for run in extra] == [43, 44]
    assert all(run.trial["max_depth"] == 4 for run in extra)
    assert len(runner.tried_configs()) == 20
    assert [path.name for path in runner.cfg.PREDICTIONS_DIR.iterdir()] == ["xgb_val_seed42.csv"]


def test_final_sampled_config_has_three_seeds(make_runner):
    """Không có cấu hình sát nhau, nhưng cấu hình cuối có lấy mẫu nên vẫn cần 3 seed."""
    shifts = {(SAMPLED, 43): 0.3, (SAMPLED, 44): -0.3}
    runner = make_runner(tune_error({SAMPLED: 4.00, NOT_SAMPLED: 4.20}, shifts))
    run_all(runner)
    final_models = dict(settings.FINAL_MODELS)
    runs, reason, importance = ex.run_final(runner, fake_explain)
    assert [run.seed for run in runs] == [42, 43, 44] and "không có" in reason
    assert [run.mape for run in runs] == pytest.approx([4.0, 4.3, 3.7])

    names = sorted(path.name for path in runner.cfg.PREDICTIONS_DIR.iterdir())
    assert names == [f"xgb_val_seed{seed}.csv" for seed in (42, 43, 44)]   # không có file test
    pred = load_predictions(runner.cfg.PREDICTIONS_DIR / names[1])
    np.testing.assert_allclose(pred["y_pred"], pred["y_true"] * 1.043)

    assert list(importance.columns) == xcfg.IMPORTANCE_COLS
    assert list(importance["value"]) == pytest.approx([4.0, 4.3, 3.7])
    assert len(read_csv(runner, "xgb_importance.csv")) == 3
    (final,) = runner.rows("final")
    assert int(final["config_no"]) == runs[0].config_no
    assert float(final["val_mape"]) == pytest.approx(4.0) and final["reason"] == reason
    assert settings.FINAL_MODELS == final_models         # script không tự chốt model

    n_rows = len(read_csv(runner, "xgb_runs.csv"))
    ex.run_final(runner, fake_explain)                   # chạy lại không thêm dòng
    assert len(read_csv(runner, "xgb_runs.csv")) == n_rows


# ---------------------------------------------------------------- Learning curve
LOCKED = {**ex.baseline_trial(), "loss": "reg:absoluteerror", "colsample_bytree": 0.8}


def curve_runner(make_runner, trial=LOCKED, locked=None, seeds=(42, 43, 44)):
    """Runner có các lần chạy và dòng final của `trial`; FINAL_MODELS giữ `locked`."""
    runner = make_runner()
    for seed in seeds:
        runner.run(trial, stage="seed", change=f"seed {seed}", seed=seed)
    runner.append("final", [{"config_no": 1, "config": ex.trial_key(trial)}], "abc123")
    runner.cfg.FINAL_MODELS = {"xgb": trial if locked is None else locked}
    runner.fit.calls.clear()
    return runner


def curve_path(runner):
    return runner.cfg.RESULTS_DIR / xcfg.CURVE_FILE


def test_curve_file_has_every_round_of_every_seed(make_runner):
    runner = curve_runner(make_runner)
    before = {path: path.read_bytes() for path in runner.cfg.RESULTS_DIR.iterdir()}
    final_models = json.dumps(runner.cfg.FINAL_MODELS)
    ex.run_curve(runner)
    assert runner.fit.calls == [(LOCKED, seed) for seed in (42, 43, 44)]

    saved = read_csv(runner, xcfg.CURVE_FILE)
    assert list(saved.columns) == ["seed", "iteration", "train_mae", "val_mae"]
    assert list(saved["seed"]) == [42] * 15 + [43] * 15 + [44] * 15
    assert list(saved["iteration"]) == list(range(15)) * 3
    assert list(saved["train_mae"]) == list(saved["seed"] + saved["iteration"])
    assert (saved["val_mae"] == 2 * saved["train_mae"]).all()

    # Chỉ thêm đúng một file mới, không đổi file kết quả, dự báo hay FINAL_MODELS
    after = {path: path.read_bytes() for path in runner.cfg.RESULTS_DIR.iterdir()}
    assert set(after) - set(before) == {curve_path(runner)}
    assert all(after[path] == content for path, content in before.items())
    assert not runner.cfg.PREDICTIONS_DIR.exists()
    assert json.dumps(runner.cfg.FINAL_MODELS) == final_models


def test_curve_uses_only_seed_42_without_sampling(make_runner):
    trial = {**LOCKED, "colsample_bytree": 1.0}
    runner = curve_runner(make_runner, trial, seeds=(42,))
    assert set(ex.run_curve(runner)["seed"]) == {42}


@pytest.mark.parametrize(
    ("changed_fit", "message"),
    [
        (lambda trial, seed: toy_error(trial, seed) + (1e-4 if seed == 44 else 0), "MAPE"),
        (None, "best_iteration"),
    ],
)
def test_curve_stops_and_writes_nothing_if_any_result_differs(make_runner, changed_fit, message):
    """Sai ở seed cuối cùng thì cũng không ghi gì, kể cả phần của các seed đã khớp."""
    runner = curve_runner(make_runner)
    if changed_fit:
        runner.fit = FakeFit(changed_fit)
    else:
        class LateMismatch(FakeFit):
            def __call__(self, trial, train, val, seed, history=None):
                result = super().__call__(trial, train, val, seed, history)
                result.best_iteration += seed == 44
                return result

        runner.fit = LateMismatch(toy_error)
    before = {path: path.read_bytes() for path in runner.cfg.RESULTS_DIR.iterdir()}
    with pytest.raises(ex.StepError, match=message):
        ex.run_curve(runner)
    assert len(runner.fit.calls) == 3
    assert before == {path: path.read_bytes() for path in runner.cfg.RESULTS_DIR.iterdir()}


def test_curve_needs_the_locked_final_config(make_runner):
    runner = curve_runner(make_runner, locked={**LOCKED, "max_depth": 4})
    with pytest.raises(ex.StepError, match="FINAL_MODELS"):     # khác dòng final
        ex.run_curve(runner)
    runner.cfg.FINAL_MODELS = {}
    with pytest.raises(ex.StepError, match="FINAL_MODELS"):     # chưa chốt
        ex.run_curve(runner)
    assert runner.fit.calls == [] and not curve_path(runner).exists()


def test_curve_needs_every_seed(make_runner):
    runner = curve_runner(make_runner, seeds=(42, 43))
    with pytest.raises(ex.StepError, match="seed 44"):
        ex.run_curve(runner)
    assert not curve_path(runner).exists()


@pytest.mark.parametrize("change", [{"loss": "reg:squarederror"}, {"target": "y_over_m1"}])
def test_curve_only_supports_mae_in_mw(make_runner, change):
    runner = curve_runner(make_runner, {**LOCKED, **change})
    with pytest.raises(ex.StepError, match="Learning curve"):
        ex.run_curve(runner)
    assert runner.fit.calls == []


def test_curve_requires_committed_code_until_it_writes(make_runner, git_commit):
    runner = curve_runner(make_runner)

    class ChangeCodeWhileTraining(FakeFit):
        def __call__(self, trial, train, val, seed, history=None):
            if seed == 44:                                   # code bị sửa trong lần train cuối
                git_commit["value"] = "abc123-dirty"
            return super().__call__(trial, train, val, seed, history)

    runner.fit = ChangeCodeWhileTraining(toy_error)
    with pytest.raises(ex.StepError, match="commit"):
        ex.run_curve(runner)
    assert len(runner.fit.calls) == 3
    with pytest.raises(ex.StepError, match="commit"):        # chưa commit thì không train
        ex.run_curve(runner)
    assert len(runner.fit.calls) == 3 and not curve_path(runner).exists()


# ------------------------------------------------------------------- Không dùng test
def test_pipeline_never_uses_test_split(make_runner, monkeypatch):
    test_start = np.datetime64("2020-03-02")
    evaluated = []

    def windows_spy(clean, days):
        assert (pd.DatetimeIndex(days) < test_start).all(), "không được tạo cửa sổ cho test"
        return make_windows(clean, days)

    real_evaluate = ex.evaluate

    def evaluate_spy(pred, split, *args, **kwargs):
        evaluated.append(split)
        assert kwargs == {} and (pred["datetime"] < test_start).all()
        return real_evaluate(pred, split, *args, **kwargs)

    monkeypatch.setattr(ex, "make_windows", windows_spy)
    monkeypatch.setattr(ex, "evaluate", evaluate_spy)
    # Chỉ loss absoluteerror giảm sai số, nên cấu hình cuối dùng được cho run_curve
    runner = make_runner(lambda trial, seed: 4.0 if trial["loss"] == "reg:absoluteerror" else 5.0)
    run_all(runner)
    ex.make_val_report(runner)
    runs, _, _ = ex.run_final(runner, fake_explain)
    runner.cfg.FINAL_MODELS = {"xgb": runs[0].trial}
    ex.run_curve(runner)
    assert curve_path(runner).exists()
    assert set(evaluated) == {"val"}
    assert not list(runner.cfg.PREDICTIONS_DIR.glob("*test*"))
