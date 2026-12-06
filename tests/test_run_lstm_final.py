"""Test cho entrypoint/run_lstm_final.py (lệnh check), chỉ dùng dữ liệu giả, không cần Keras."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import make_cfg

from config import settings as cfg
from entrypoint import run_lstm_final as script
from src.evaluate import LockedTestError, _to_json, load_predictions

CONFIG = {
    "units": 64, "n_layers": 1, "dense_units": 0, "dropout": 0.1, "learning_rate": 0.001,
    "batch_size": 64, "max_epochs": 200, "patience": 10, "loss": "mae",
    "seq_cols": ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_weekend", "is_holiday"],
    "day_cols": ["dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday"],
}
SCALER = {"mean": 32254.272884853825, "scale": 6461.774611384285}
SEEDS = (42, 43, 44)


def fake_pred(seed: int) -> pd.DataFrame:
    """Bảng dự báo giả của 2 ngày, khác nhau theo seed."""
    times = pd.date_range("2016-01-01", periods=48, freq="h")
    y_true = 30_000 + 1_000 * np.sin(np.arange(48) / 4)
    return pd.DataFrame({"datetime": times, "y_true": y_true, "y_pred": y_true * (1 + seed / 10_000)})


def fake_score(pred: pd.DataFrame) -> float:
    """MAPE giả (%), đủ để so các bảng với nhau."""
    return float((np.abs(pred["y_pred"] - pred["y_true"]) / pred["y_true"]).mean() * 100)


def fake_results(config=CONFIG, seeds=SEEDS, **extra) -> pd.DataFrame:
    """Bảng results giả: 1 dòng cấu hình khác và 1 dòng cho mỗi seed của cấu hình cuối."""
    other = dict(CONFIG, units=32)
    rows = [{"model": "lstm", "config": _to_json(other), "seed": 42, "val_mape": 9.9}]
    rows += [
        {"model": "lstm", "config": _to_json(config), "seed": seed, "val_mape": fake_score(fake_pred(seed))}
        for seed in seeds
    ]
    table = pd.DataFrame(rows).reindex(columns=cfg.RESULT_COLS)
    for column, value in extra.items():
        table[column] = value
    return table


def write_pred(pred: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(path, index=False, date_format=cfg.RAW_DATETIME_FORMAT)


@pytest.fixture
def setup(tmp_path):
    """Thư mục best/ và predictions/ giả, giống cấu trúc thật."""
    best = tmp_path / "best"
    best.mkdir()
    (best / "config.json").write_text(json.dumps({"config_no": 14, "config": CONFIG}, indent=2), encoding="utf-8")
    (best / "scaler.json").write_text(json.dumps(SCALER), encoding="utf-8")
    config = make_cfg(PREDICTIONS_DIR=tmp_path / "predictions")
    for seed in SEEDS:
        write_pred(fake_pred(seed), best / f"pred_val_seed{seed}.csv")
        write_pred(fake_pred(seed), config.PREDICTIONS_DIR / f"lstm_val_seed{seed}.csv")
    return SimpleNamespace(best=best, cfg=config, root=tmp_path)


def run(setup, *, offsets=None, sha=script.CLEAN_SHA256, scaler=SCALER, results=None):
    """Chạy run_check với model giả: dự báo của seed k lệch offsets[k] MW so với file đã lưu."""
    offsets = offsets or {}

    def predict_val(config, seed):
        assert config == CONFIG
        pred = fake_pred(seed)
        pred["y_pred"] += offsets.get(seed, 0.0)
        return pred

    fitted = SimpleNamespace(mean_=np.array([scaler["mean"]]), scale_=np.array([scaler["scale"]]))
    return script.run_check(
        best_dir=setup.best,
        clean_sha256=sha,
        results=fake_results() if results is None else results,
        predict_val=predict_val,
        scaler=fitted,
        load_preds=load_predictions,
        score=fake_score,
        cfg=setup.cfg,
    )


# ------------------------------------------------------------------- run_check
def test_check_passes_when_everything_matches(setup):
    ok, info, table, _ = run(setup)
    assert ok and info["clean_ok"] and info["scaler_ok"] and info["config_no"] == 14
    assert table["seed"].tolist() == list(SEEDS)
    assert (table["gap_best"] == 0).all() and (table["gap_predictions"] == 0).all()
    assert np.allclose(table["mape_saved"], table["mape_results"])


def test_check_fails_when_reloaded_model_drifts(setup):
    ok, _, table, _ = run(setup, offsets={43: 0.02})
    assert not ok
    assert table.set_index("seed")["ok"].to_dict() == {42: True, 43: False, 44: True}
    assert table.set_index("seed").loc[43, "gap_best"] == pytest.approx(0.02, abs=1e-6)


def test_small_drift_within_tolerance_passes(setup):
    ok, _, table, _ = run(setup, offsets={42: 0.009, 44: -0.009})
    assert ok and table["gap_best"].max() == pytest.approx(0.009, abs=1e-6)


def test_tolerance_is_not_loosened():
    assert script.RELOAD_TOL_MW == 0.01


def test_check_fails_on_wrong_clean_hash(setup):
    ok, info, _, _ = run(setup, sha="0" * 64)
    assert not ok and not info["clean_ok"]


def test_check_fails_when_scaler_differs(setup):
    ok, info, _, _ = run(setup, scaler=dict(SCALER, mean=SCALER["mean"] + 1e-3))
    assert not ok and not info["scaler_ok"]


def test_check_fails_when_saved_mape_differs_from_results(setup):
    results = fake_results()
    results.loc[results["seed"] == 44, "val_mape"] += 0.01
    ok, _, table, _ = run(setup, results=results)
    assert not ok and not table.set_index("seed").loc[44, "ok"]


def test_check_fails_when_predictions_file_differs(setup):
    pred = fake_pred(42)
    pred["y_pred"] += 0.5
    write_pred(pred, setup.cfg.PREDICTIONS_DIR / "lstm_val_seed42.csv")
    ok, _, table, _ = run(setup)
    assert not ok and table.set_index("seed").loc[42, "gap_predictions"] == pytest.approx(0.5)


def test_check_writes_no_files(setup):
    before = sorted(path for path in setup.root.rglob("*"))
    run(setup)
    run(setup, offsets={43: 1.0})
    assert sorted(path for path in setup.root.rglob("*")) == before


# ----------------------------------------------------- config.json và results
def test_config_json_matches_log_result_format():
    assert script.config_json(CONFIG) == _to_json(CONFIG)


@pytest.mark.parametrize(
    "results",
    [
        fake_results(config=dict(CONFIG, units=128)),     # config.json không khớp results
        fake_results(seeds=(42, 43)),                     # thiếu seed
        fake_results(seeds=(42, 43, 44, 44)),             # seed lặp
    ],
)
def test_check_requires_one_row_per_final_seed(setup, results):
    with pytest.raises(ValueError, match="seed"):
        run(setup, results=results)


def test_check_ignores_rows_of_a_test_run(setup):
    """Sau lần chạy test, results có thêm 3 dòng có cột test; check chỉ dùng dòng tune."""
    tested = fake_results().iloc[1:].assign(test_mape=3.0)
    result = run(setup, results=pd.concat([fake_results(), tested], ignore_index=True))
    assert result.ok and list(result.table["seed"]) == list(SEEDS)
    with pytest.raises(ValueError, match="seed"):          # chỉ có dòng test thì không đủ seed
        run(setup, results=tested)


def test_check_returns_val_predictions(setup):
    result = run(setup, offsets={43: 0.005})
    assert sorted(result.val_preds) == list(SEEDS)
    gap = result.val_preds[43]["y_pred"] - fake_pred(43)["y_pred"]
    np.testing.assert_allclose(gap, 0.005)


# -------------------------------------------------------------- prediction_gap
def test_prediction_gap_requires_same_hours_and_truth():
    ref = fake_pred(42)
    assert script.prediction_gap(ref, ref) == 0
    with pytest.raises(ValueError, match="giờ"):
        script.prediction_gap(ref.iloc[1:], ref)
    shifted = ref.assign(datetime=ref["datetime"] + pd.Timedelta(hours=1))
    with pytest.raises(ValueError, match="giờ"):
        script.prediction_gap(shifted, ref)
    with pytest.raises(ValueError, match="y_true"):
        script.prediction_gap(ref.assign(y_true=ref["y_true"] + 1), ref)


# ------------------------------------------------------------------------ main
@pytest.mark.parametrize("command", ["check", "test"])
@pytest.mark.parametrize("passed, code", [(True, 0), (False, 1)])
def test_main_exit_code(monkeypatch, command, passed, code):
    called = []
    for name in ("check", "test"):
        monkeypatch.setattr(script, name, lambda best_dir, name=name: called.append(name) or passed)
    assert script.main([command]) == code
    assert called == [command]


@pytest.mark.parametrize("error", [script.CheckFailed("check"), LockedTestError("cổng"), ValueError("x")])
def test_main_exit_code_when_test_stops(monkeypatch, capsys, error):
    def broken(best_dir):
        raise error

    monkeypatch.setattr(script, "test", broken)
    assert script.main(["test"]) == 1
    assert "KHÔNG ĐẠT" in capsys.readouterr().out


def test_main_exit_code_on_error(monkeypatch, capsys):
    def broken(best_dir):
        raise ValueError("thiếu seed")

    monkeypatch.setattr(script, "check", broken)
    assert script.main(["check"]) == 1
    assert "KHÔNG ĐẠT" in capsys.readouterr().out


def test_commands():
    assert script.COMMANDS == ("check", "test")
    with pytest.raises(SystemExit):
        script.main(["predict"])


# ---------------------------------------------------------------- Lệnh test
# Dữ liệu giả của A và B: train, val và test giả trong năm 2020, không có cửa sổ test thật nào.
from xgb_testing import make_toy_cfg, make_toy_load  # noqa: E402

from src import evaluate as evaluate_module  # noqa: E402
from src.evaluate import load_all_results  # noqa: E402
from src.make_samples import get_target_days, make_windows, to_predictions  # noqa: E402

OTHER = dict(CONFIG, units=32)
VAL_ERROR, TEST_ERROR = 0.03, 0.02


@pytest.fixture
def git_commit(monkeypatch):
    current = {"value": "abc123"}
    monkeypatch.setattr(evaluate_module, "get_git_commit", lambda *args, **kwargs: current["value"])
    return current


class ToyRun:
    """Thư mục best/, results/lstm.csv và các hàm giả cho run_test trên dữ liệu giả."""

    def __init__(self, tmp_path, check_ok=True):
        self.clean = make_toy_load()
        self.cfg = make_toy_cfg(tmp_path)
        self.cfg.REPORT_YEAR = 2020
        self.cfg.FINAL_MODELS = {"xgb": {"loss": "reg:absoluteerror"}, "lstm": CONFIG}
        self.best = tmp_path / "best"
        self.best.mkdir()
        (self.best / "config.json").write_text(json.dumps({"config_no": 14, "config": CONFIG}), encoding="utf-8")
        days = get_target_days(self.clean, self.cfg).days
        self.windows = {split: make_windows(self.clean, days[split]) for split in ("val", "test")}
        rows = [{"model": "lstm", "config": _to_json(OTHER), "seed": 42, "val_mape": 9.0,
                 "train_seconds": 1.0, "hardware": "GPU x2"}]
        rows += [{"model": "lstm", "config": _to_json(CONFIG), "seed": seed, "val_mape": 3.0,
                  "train_seconds": 100.0 + seed, "hardware": "GPU x2"} for seed in SEEDS]
        path = self.cfg.RESULTS_DIR / "lstm.csv"
        path.parent.mkdir(parents=True)
        pd.DataFrame(rows).reindex(columns=cfg.RESULT_COLS).to_csv(path, index=False, lineterminator="\n")
        self.check_ok = check_ok
        self.calls = []

    def pred(self, split, error):
        windows = self.windows[split]
        return to_predictions(windows.target_index, windows.y * (1 + error), self.clean)

    def check(self):
        self.calls.append("check")
        val_preds = {seed: self.pred("val", VAL_ERROR) for seed in SEEDS}
        return script.CheckResult(self.check_ok, {}, pd.DataFrame(), val_preds)

    def predict_test(self, config, seed):
        assert config == CONFIG
        self.calls.append(("test", seed))
        return self.pred("test", TEST_ERROR)

    def run(self, predict_test=None):
        results = load_all_results(self.cfg.RESULTS_DIR, self.cfg)
        return script.run_test(
            self.best, results, self.clean, self.check, predict_test or self.predict_test, self.cfg
        )

    def snapshot(self):
        folders = [self.cfg.RESULTS_DIR, self.cfg.PREDICTIONS_DIR]
        return {p: p.read_bytes() for folder in folders if folder.exists() for p in folder.iterdir()}


def test_test_command_writes_predictions_rows_and_metrics(tmp_path, git_commit):
    toy = ToyRun(tmp_path)
    final_models = json.dumps(toy.cfg.FINAL_MODELS)
    table = toy.run()
    assert toy.calls == ["check"] + [("test", seed) for seed in SEEDS]      # check trước khi dự báo test
    assert list(table["seed"]) == list(SEEDS)
    assert list(table["val_mape"]) == pytest.approx([3.0] * 3)             # val của model nạp lại
    assert list(table["test_mape"]) == pytest.approx([2.0] * 3)

    names = sorted(p.name for p in toy.cfg.PREDICTIONS_DIR.iterdir())
    assert names == [f"lstm_test_seed{seed}.csv" for seed in SEEDS]
    results = load_all_results(toy.cfg.RESULTS_DIR, toy.cfg)
    tested = results[results["test_mape"].notna()]
    assert list(tested["seed"]) == list(SEEDS) and set(tested["config"]) == {_to_json(CONFIG)}
    assert list(tested["train_seconds"]) == [142.0, 143.0, 144.0]          # chép từ dòng tune
    assert set(tested["hardware"]) == {"GPU x2"} and set(tested["n_configs"]) == {2}
    assert tested["test_mape_2017"].notna().all()

    metrics = pd.read_csv(toy.cfg.RESULTS_DIR / "lstm_test_metrics.csv")
    assert list(metrics["seed"].unique()) == list(SEEDS) and "year" in set(metrics["group"])
    assert json.dumps(toy.cfg.FINAL_MODELS) == final_models


def test_failed_check_stops_before_test(tmp_path, git_commit):
    toy = ToyRun(tmp_path, check_ok=False)
    before = toy.snapshot()
    with pytest.raises(script.CheckFailed):
        toy.run()
    assert toy.calls == ["check"]                                          # không dự báo test
    assert toy.snapshot() == before


def test_second_run_is_blocked(tmp_path, git_commit):
    toy = ToyRun(tmp_path)
    toy.run()
    before, toy.calls = toy.snapshot(), []
    with pytest.raises(LockedTestError, match="chỉ chạy một lần"):
        toy.run()
    assert toy.calls == [] and toy.snapshot() == before


@pytest.mark.parametrize("lstm", [dict(CONFIG, units=128), None])
def test_final_models_must_match_config_json(tmp_path, git_commit, lstm):
    toy = ToyRun(tmp_path)
    toy.cfg.FINAL_MODELS = {"xgb": {"loss": "reg:absoluteerror"}} | ({"lstm": lstm} if lstm else {})
    with pytest.raises(ValueError, match="FINAL_MODELS"):
        toy.run()
    assert toy.calls == []


def test_gate_needs_xgb_in_final_models(tmp_path, git_commit):
    toy = ToyRun(tmp_path)
    toy.cfg.FINAL_MODELS = {"lstm": CONFIG}
    with pytest.raises(LockedTestError, match="xgb"):
        toy.run()
    assert toy.calls == []


def test_code_must_stay_committed(tmp_path, git_commit):
    toy = ToyRun(tmp_path)
    git_commit["value"] = "abc123-dirty"
    with pytest.raises(LockedTestError, match="commit"):
        toy.run()
    assert toy.calls == []

    git_commit["value"] = "abc123"

    def change_code_while_predicting(config, seed):
        git_commit["value"] = "abc123-dirty"
        return toy.predict_test(config, seed)

    before = toy.snapshot()
    with pytest.raises(LockedTestError, match="commit"):
        toy.run(change_code_while_predicting)
    assert toy.snapshot() == before
