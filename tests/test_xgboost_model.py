"""Test train, dự báo và importance của model A, chỉ dùng dữ liệu giả và ít cây.

Cần requirements-xgb.txt; máy không cài xgboost thì cả file được bỏ qua.
"""

import numpy as np
import pandas as pd
import pytest
from xgb_testing import N_VAL_DAYS, make_toy_cfg, make_toy_load, make_xcfg

pytest.importorskip("xgboost")

from config import xgb_settings as xcfg  # noqa: E402
from entrypoint import run_xgboost  # noqa: E402
from src import evaluate as evaluate_module  # noqa: E402
from src.make_samples import get_target_days, make_windows  # noqa: E402
from src.pipelines import xgboost_experiment as ex  # noqa: E402
from src.pipelines import xgboost_importance as xi  # noqa: E402
from src.pipelines import xgboost_model as xm  # noqa: E402
from src.pipelines.xgboost_features import mean_previous_day  # noqa: E402

# Mọi feature trừ nhóm cờ; gồm cả load_d1_h_plus1 có NaN ở h = 23
FEATURES = [
    name for group, names in xcfg.FEATURE_GROUPS.items() if group != "flags" for name in names
]


def make_trial(**overrides) -> dict:
    """Cấu hình nhỏ, chạy nhanh."""
    small = {"learning_rate": 0.3, "max_depth": 3, "max_trees": 60, "early_stopping_rounds": 5}
    return {**ex.baseline_trial(), "features": FEATURES, **small, "nthread": 2, **overrides}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """(train, val) của dữ liệu giả."""
    clean = make_toy_load()
    days = get_target_days(clean, make_toy_cfg(tmp_path_factory.mktemp("toy"))).days
    return make_windows(clean, days["train"]), make_windows(clean, days["val"])


def fit(data, seed=42, **overrides):
    return xm.fit_model(make_trial(**overrides), *data, seed)


@pytest.fixture(scope="module")
def ratio_fit(data):
    """Một lần train với target y / M(1), có dừng sớm."""
    return fit(data, target="y_over_m1")


# ------------------------------------------------------------- Train và dự báo
@pytest.mark.parametrize("loss", xcfg.LOSSES)
@pytest.mark.parametrize("target", xcfg.TARGETS)
def test_predictions_are_in_mw(data, loss, target):
    result = fit(data, loss=loss, target=target)
    assert result.y_pred.shape == (N_VAL_DAYS, 24)
    assert (np.abs(result.y_pred / data[1].y - 1) < 0.5).all()
    metric = {"reg:squarederror": "rmse", "reg:absoluteerror": "mae"}[loss]
    assert f'"{metric}"' in result.booster.save_config()


@pytest.mark.parametrize("loss", xcfg.LOSSES)
@pytest.mark.parametrize("sampling", [{}, {"subsample": 0.7, "colsample_bytree": 0.6}])
def test_same_config_gives_same_result(data, loss, sampling):
    first, second = (fit(data, loss=loss, **sampling) for _ in range(2))
    np.testing.assert_array_equal(first.y_pred, second.y_pred)
    assert first.best_iteration == second.best_iteration


def test_seed_only_matters_with_sampling(data):
    """Cơ sở của quy tắc: cấu hình không lấy mẫu chỉ cần chạy seed 42."""
    np.testing.assert_array_equal(fit(data, seed=42).y_pred, fit(data, seed=43).y_pred)
    sampled = {"subsample": 0.7, "colsample_bytree": 0.6}
    a, b = fit(data, seed=42, **sampled), fit(data, seed=43, **sampled)
    assert not np.array_equal(a.y_pred, b.y_pred)


def test_prediction_only_uses_trees_up_to_best_iteration(data, ratio_fit):
    result, val = ratio_fit, data[1]
    assert result.booster.num_boosted_rounds() == result.best_iteration + 1 + 5   # đã dừng sớm
    assert not result.hit_cap
    matrix = xm.make_dmatrix(result.X_val)
    best = result.booster[: result.best_iteration + 1].predict(matrix).reshape(-1, 24)
    scale = mean_previous_day(val.X_raw)[:, None]
    np.testing.assert_allclose(result.y_pred, best * scale, rtol=1e-6)
    # Nếu quên iteration_range thì kết quả khác hẳn, test này sẽ phát hiện được
    every_tree = result.booster.predict(matrix).reshape(-1, 24) * scale
    assert np.abs(result.y_pred - every_tree).max() > 1


def test_nan_is_kept_as_missing_value(data, ratio_fit):
    """NaN của load_d1_h_plus1 không bị điền giá trị, và dự báo ở h = 23 vẫn hữu hạn."""
    missing = ratio_fit.X_val.isna()
    assert list(missing.columns[missing.any()]) == ["load_d1_h_plus1"]
    assert list(np.flatnonzero(missing["load_d1_h_plus1"])) == [24 * i + 23 for i in range(N_VAL_DAYS)]
    matrix = xm.make_dmatrix(ratio_fit.X_val)
    assert matrix.num_nonmissing() == ratio_fit.X_val.size - N_VAL_DAYS
    assert np.isfinite(ratio_fit.y_pred).all()


def test_hit_cap(data):
    result = fit(data, max_trees=4, learning_rate=0.05)
    assert result.hit_cap and result.booster.num_boosted_rounds() == 4


def test_early_stopping_uses_val_loss_of_transformed_target(data, monkeypatch):
    """evals chỉ có val, và nhãn của val là target đã biến đổi."""
    calls = []
    real_train = xm.xgb.train

    def spy(params, dtrain, **kwargs):
        calls.append((params, dtrain, kwargs))
        return real_train(params, dtrain, **kwargs)

    monkeypatch.setattr(xm.xgb, "train", spy)
    train, val = data
    fit(data, target="y_over_m1", loss="reg:absoluteerror")
    (params, dtrain, kwargs), = calls
    (dval, name), = kwargs["evals"]
    assert name == "val" and kwargs["early_stopping_rounds"] == 5
    for matrix, windows in ((dtrain, train), (dval, val)):
        expected = (windows.y / windows.X_raw[:, -24:].mean(axis=1)[:, None]).ravel()
        np.testing.assert_allclose(matrix.get_label(), expected, rtol=1e-6)
        assert matrix.feature_names == FEATURES
    assert (params["objective"], params["eval_metric"], params["seed"]) == (
        "reg:absoluteerror", "mae", 42,
    )
    assert not set(xm.NON_BOOSTER_KEYS) & set(params)
    assert {"gamma", "reg_alpha", "reg_lambda", "nthread", "max_bin"} <= set(params)


@pytest.mark.parametrize("sampling", [{}, {"colsample_bytree": 0.6}])
def test_history_does_not_change_training(data, sampling):
    """Ghi thêm loss của train không được làm đổi dự báo hay điểm dừng sớm."""
    options = {"loss": "reg:absoluteerror", **sampling}
    plain, history = fit(data, **options), {}
    recorded = xm.fit_model(make_trial(**options), *data, 42, history)
    np.testing.assert_array_equal(plain.y_pred, recorded.y_pred)
    assert plain.best_iteration == recorded.best_iteration
    assert plain.booster.num_boosted_rounds() == recorded.booster.num_boosted_rounds()
    assert not recorded.hit_cap                          # có dừng sớm, nên điểm dừng là thật


def test_history_is_mae_in_mw_at_every_round(data):
    """Loss đã ghi khớp MAE tự tính trên MW, và best_iteration là vòng val thấp nhất."""
    train, val = data
    history = {}
    result = xm.fit_model(make_trial(loss="reg:absoluteerror"), train, val, 42, history)
    assert list(history) == ["train", "val"]             # val đứng cuối để dừng sớm theo val
    n_rounds = result.booster.num_boosted_rounds()
    assert n_rounds == result.best_iteration + 1 + 5
    losses = {name: values["mae"] for name, values in history.items()}
    assert len(losses["train"]) == len(losses["val"]) == n_rounds
    assert int(np.argmin(losses["val"])) == result.best_iteration
    assert int(np.argmin(losses["train"])) != result.best_iteration

    for name, windows in (("train", train), ("val", val)):
        X = xm.build_features(windows.X_raw, windows.target_index, FEATURES)
        for iteration in (0, result.best_iteration, n_rounds - 1):
            pred = xm.predict_mw(result.booster, X, iteration, windows.X_raw, "y")
            expected = np.abs(pred - windows.y).mean()
            assert losses[name][iteration] == pytest.approx(expected, rel=1e-5)


# ------------------------------------------- Hàm tạo feature truyền từ ngoài (mục 5B)
def fit_like_before(trial: dict, train, val, seed: int) -> tuple[np.ndarray, int]:
    """Các bước train của fit_model TRƯỚC khi thêm make_features, chép lại để so sánh."""
    import xgboost as xgb

    old_non_booster = ("features", "target", "loss", "max_trees", "early_stopping_rounds")
    target = trial["target"]
    X_train = xm.build_features(train.X_raw, train.target_index, trial["features"])
    X_val = xm.build_features(val.X_raw, val.target_index, trial["features"])
    params = {key: value for key, value in trial.items() if key not in old_non_booster}
    params |= {"objective": trial["loss"], "eval_metric": xcfg.EVAL_METRICS[trial["loss"]], "seed": seed}
    dtrain = xm.make_dmatrix(X_train, xm.transform_target(train.y, train.X_raw, target).ravel())
    dval = xm.make_dmatrix(X_val, xm.transform_target(val.y, val.X_raw, target).ravel())
    booster = xgb.train(
        params, dtrain, num_boost_round=trial["max_trees"], evals=[(dval, "val")],
        early_stopping_rounds=trial["early_stopping_rounds"], verbose_eval=False,
    )
    best = int(booster.best_iteration)
    return xm.predict_mw(booster, X_val, best, val.X_raw, target), best


@pytest.mark.parametrize("loss", xcfg.LOSSES)
@pytest.mark.parametrize("target", xcfg.TARGETS)
@pytest.mark.parametrize("sampling", [{}, {"subsample": 0.7, "colsample_bytree": 0.6}])
def test_default_feature_maker_gives_same_result_as_before(data, loss, target, sampling):
    trial = make_trial(loss=loss, target=target, **sampling)
    expected, best = fit_like_before(trial, *data, 42)
    for result in (
        xm.fit_model(trial, *data, 42),
        xm.fit_model(trial, *data, 42, make_features=xm.make_a_features),
    ):
        np.testing.assert_array_equal(result.y_pred, expected)
        assert result.best_iteration == best


def test_custom_feature_maker_is_used(data):
    calls = []
    names = ["lag_24", "hour"]

    def maker(X_raw, target_index, trial):
        calls.append((X_raw, trial))
        return xm.build_features(X_raw, target_index, names)

    trial = make_trial()
    result = xm.fit_model(trial, *data, 42, make_features=maker)
    assert list(result.X_val.columns) == names
    assert [X_raw is w.X_raw for (X_raw, _), w in zip(calls, data, strict=True)] == [True, True]
    assert all(passed is trial for _, passed in calls)


def test_booster_params_drop_non_booster_keys():
    trial = make_trial()
    params = xm.booster_params({**trial, "cal_cols": ["hour"]})
    assert not set(xm.NON_BOOSTER_KEYS) & set(params)
    assert params == xm.booster_params(trial)
    assert set(params) == set(xcfg.BASE_PARAMS) - set(xm.NON_BOOSTER_KEYS)


def test_unknown_trial_key_is_rejected(data):
    with pytest.raises(ValueError, match="không phải tham số"):
        xm.booster_params({**make_trial(), "colsample_bylevel": 0.5})
    with pytest.raises(ValueError, match="không phải tham số"):
        xm.fit_model({**make_trial(), "seed": 1}, *data, 42)


# ------------------------------------------------------------------- Importance
def test_gain_only_uses_trees_up_to_best_iteration(ratio_fit):
    table = xi.gain_importance(ratio_fit)
    assert set(table["method"]) == {"gain", "total_gain"}
    total = table[table["method"] == "total_gain"].set_index("name")["value"]
    assert list(total.index) == FEATURES                 # có cả feature không được dùng (gain 0)
    best = ratio_fit.booster[: ratio_fit.best_iteration + 1]
    expected = best.get_score(importance_type="total_gain")
    assert total[total > 0].to_dict() == pytest.approx(expected)
    assert expected != ratio_fit.booster.get_score(importance_type="total_gain")


def test_shap_adds_up_to_prediction(data, ratio_fit):
    values, val = xi.shap_values(ratio_fit), data[1]
    assert values.shape == (24 * N_VAL_DAYS, len(FEATURES) + 1)
    mw = values.sum(axis=1).reshape(-1, 24) * mean_previous_day(val.X_raw)[:, None]
    np.testing.assert_allclose(mw, ratio_fit.y_pred, rtol=1e-5)


def test_shap_table(data, ratio_fit):
    val = data[1]
    table = xi.shap_importance(ratio_fit, val.target_index, "y_over_m1")
    assert set(table["unit"]) == {"ratio_to_m1"}
    assert set(xi.shap_importance(ratio_fit, val.target_index, "y")["unit"]) == {"MW"}
    counts = table.groupby("level")["level_value"].nunique().to_dict()
    assert counts == {"overall": 1, "hour": 24, "season": 2}     # val giả chỉ có DJF và MAM

    absolute = np.abs(xi.shap_values(ratio_fit)[:, :-1])
    hours = pd.DatetimeIndex(val.target_index.ravel()).hour
    column = FEATURES.index("lag_24")
    row = table[(table["level"] == "hour") & (table["level_value"] == "5")].set_index("name")
    assert row.loc["lag_24", "value"] == pytest.approx(absolute[hours == 5, column].mean(), rel=1e-5)
    overall = table[table["level"] == "overall"].set_index("name")["value"]
    assert overall["lag_24"] == pytest.approx(absolute[:, column].mean(), rel=1e-5)


def make_score(y):
    """MAPE giả lập để test permutation (chạy thật thì dùng evaluate)."""
    return lambda y_pred: float((np.abs(y - y_pred) / y).mean() * 100)


def test_permutation_by_group(data, ratio_fit):
    val = data[1]
    before = ratio_fit.X_val.copy()
    args = (ratio_fit, val.X_raw, "y_over_m1", make_score(val.y))
    table = xi.permutation_importance(*args)
    assert set(table["name"]) == {"lag", "d1_stats", "calendar", "trend"}   # không có nhóm cờ
    assert (table.groupby("name")["repeat"].nunique() == 5).all() and len(table) == 20
    assert table.groupby("name")["value"].mean().max() > 1                  # có nhóm quan trọng
    pd.testing.assert_frame_equal(table, xi.permutation_importance(*args))  # seed cố định
    pd.testing.assert_frame_equal(before, ratio_fit.X_val)                  # không sửa X_val


def test_permutation_shuffles_whole_rows_of_a_group(data, ratio_fit, monkeypatch):
    """Cột cùng nhóm dùng chung hoán vị, cột ngoài nhóm giữ nguyên, các nhóm dùng chung hoán vị."""
    val, original = data[1], ratio_fit.X_val
    shuffled = []

    def fake_predict(booster, X, *args):
        shuffled.append(X.copy())
        return val.y

    monkeypatch.setattr(xi, "predict_mw", fake_predict)
    xi.permutation_importance(ratio_fit, val.X_raw, "y_over_m1", make_score(val.y))
    groups = ["lag", "d1_stats", "calendar", "trend"]
    for repeat in range(5):
        order = np.random.default_rng([42, repeat]).permutation(len(original))
        for number, group in enumerate(groups):
            expected = original.copy()
            names = xcfg.FEATURE_GROUPS[group]
            expected[names] = original[names].to_numpy()[order]
            actual = shuffled[repeat * len(groups) + number]
            pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_permutation_needs_a_group_for_every_feature(data, ratio_fit):
    groups = {name: names for name, names in xcfg.FEATURE_GROUPS.items() if name != "trend"}
    with pytest.raises(ValueError, match="FEATURE_GROUPS"):
        xi.permutation_importance(
            ratio_fit, data[1].X_raw, "y_over_m1", make_score(data[1].y),
            make_xcfg(FEATURE_GROUPS=groups),
        )


# ----------------------------------------------------- Cả quy trình và script
def test_full_pipeline_on_toy_data(tmp_path, monkeypatch):
    """Chạy đủ các bước bằng xgboost thật trên dữ liệu giả, với rất ít cây."""
    for module in (ex, evaluate_module):
        monkeypatch.setattr(module, "get_git_commit", lambda *args, **kwargs: "abc123")
    small = {**xcfg.BASE_PARAMS, "max_trees": 15, "early_stopping_rounds": 5, "nthread": 2}
    sets = tuple((0.05, 3, 1, 1.0, 1.0, float(k)) for k in range(2, 8))
    toy_xcfg = make_xcfg(
        BASE_PARAMS=small, OBSERVED_CHANGES=(), TUNE_PARAM_SETS=sets,
        TUNE_SPARE_SET=(0.3, 3, 1, 0.8, 1.0, 1.0),       # tốt hơn hẳn vì có ít cây
    )
    runner = ex.Runner(make_toy_load(), xm.fit_model, make_toy_cfg(tmp_path), toy_xcfg)
    ex.run_baseline(runner)
    ex.run_ablation(runner)
    ex.make_val_report(runner)
    ex.run_observed(runner)
    assert len(ex.run_tune(runner)) == 16 and len(runner.tried_configs()) == 20

    runs, _, importance = ex.run_final(runner, xi.compute_importance)
    assert set(importance["method"]) == {"gain", "total_gain", "shap", "permutation"}
    assert sorted(importance["seed"].unique()) == sorted(run.seed for run in runs)
    saved = pd.read_csv(tmp_path / "results" / "xgb_importance.csv")
    assert list(saved.columns) == xcfg.IMPORTANCE_COLS and len(saved) == len(importance)


def test_curve_on_toy_data(tmp_path, monkeypatch, capsys):
    """Lệnh curve chạy bằng xgboost thật trên dữ liệu giả và khớp kết quả đã ghi."""
    for module in (ex, evaluate_module):
        monkeypatch.setattr(module, "get_git_commit", lambda *args, **kwargs: "abc123")
    trial = make_trial(loss="reg:absoluteerror", colsample_bytree=0.6)
    runner = ex.Runner(make_toy_load(), xm.fit_model, make_toy_cfg(tmp_path), make_xcfg())
    runs = [
        runner.run(trial, stage="seed", change=f"seed {seed}", seed=seed) for seed in (42, 43, 44)
    ]
    runner.append("final", [{"config_no": 1, "config": ex.trial_key(trial)}], "abc123")
    runner.cfg.FINAL_MODELS = {"xgb": trial}
    run_xgboost.print_curve(runner)
    assert "khớp số đã ghi" in capsys.readouterr().out

    saved = pd.read_csv(tmp_path / "results" / xcfg.CURVE_FILE)
    for run in runs:
        curve = saved[saved["seed"] == run.seed].set_index("iteration")
        assert list(curve.index) == list(range(run.best_iteration + 1 + 5))
        assert curve["val_mae"].idxmin() == run.best_iteration


def test_script_runs_the_requested_step(tmp_path, monkeypatch, capsys):
    """Script chạy đúng lệnh, và dừng trước khi train nếu code chưa commit."""
    toy = make_toy_cfg(tmp_path)
    runner = ex.Runner(make_toy_load(), None, toy, make_xcfg())
    monkeypatch.setattr(run_xgboost, "load_clean", lambda: None)
    monkeypatch.setattr(run_xgboost.experiment, "Runner", lambda clean, fit: runner)
    called = []
    monkeypatch.setattr(run_xgboost.experiment, "run_baseline", called.append)
    monkeypatch.setattr(run_xgboost, "print_curve", lambda r: called.append("curve"))

    monkeypatch.setattr(ex, "get_git_commit", lambda *args: "abc123-dirty")
    with pytest.raises(ex.StepError, match="commit"):
        run_xgboost.main(["baseline"])
    assert called == []

    monkeypatch.setattr(ex, "get_git_commit", lambda *args: "abc123")
    run_xgboost.main(["baseline"])
    assert called == [runner] and "0/20" in capsys.readouterr().out
    run_xgboost.main(["curve"])
    assert called == [runner, "curve"]
    # Lệnh test (bản 27) chỉ gọi print_test, không in bảng các lần chạy trên val
    monkeypatch.setattr(run_xgboost, "print_test", lambda r: called.append("test"))
    capsys.readouterr()
    run_xgboost.main(["test"])
    assert called == [runner, "curve", "test"] and "Chưa dùng test" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run_xgboost.main(["predict"])
