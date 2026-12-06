"""Test cho entrypoint/run_lstm_final.py (lệnh check), chỉ dùng dữ liệu giả, không cần Keras."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import make_cfg

from config import settings as cfg
from entrypoint import run_lstm_final as script
from src.evaluate import _to_json, load_predictions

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
    ok, info, table = run(setup)
    assert ok and info["clean_ok"] and info["scaler_ok"] and info["config_no"] == 14
    assert table["seed"].tolist() == list(SEEDS)
    assert (table["gap_best"] == 0).all() and (table["gap_predictions"] == 0).all()
    assert np.allclose(table["mape_saved"], table["mape_results"])


def test_check_fails_when_reloaded_model_drifts(setup):
    ok, _, table = run(setup, offsets={43: 0.02})
    assert not ok
    assert table.set_index("seed")["ok"].to_dict() == {42: True, 43: False, 44: True}
    assert table.set_index("seed").loc[43, "gap_best"] == pytest.approx(0.02, abs=1e-6)


def test_small_drift_within_tolerance_passes(setup):
    ok, _, table = run(setup, offsets={42: 0.009, 44: -0.009})
    assert ok and table["gap_best"].max() == pytest.approx(0.009, abs=1e-6)


def test_tolerance_is_not_loosened():
    assert script.RELOAD_TOL_MW == 0.01


def test_check_fails_on_wrong_clean_hash(setup):
    ok, info, _ = run(setup, sha="0" * 64)
    assert not ok and not info["clean_ok"]


def test_check_fails_when_scaler_differs(setup):
    ok, info, _ = run(setup, scaler=dict(SCALER, mean=SCALER["mean"] + 1e-3))
    assert not ok and not info["scaler_ok"]


def test_check_fails_when_saved_mape_differs_from_results(setup):
    results = fake_results()
    results.loc[results["seed"] == 44, "val_mape"] += 0.01
    ok, _, table = run(setup, results=results)
    assert not ok and not table.set_index("seed").loc[44, "ok"]


def test_check_fails_when_predictions_file_differs(setup):
    pred = fake_pred(42)
    pred["y_pred"] += 0.5
    write_pred(pred, setup.cfg.PREDICTIONS_DIR / "lstm_val_seed42.csv")
    ok, _, table = run(setup)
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


def test_check_rejects_rows_with_test_metrics(setup):
    with pytest.raises(ValueError, match="test"):
        run(setup, results=fake_results(test_mape=3.0))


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
@pytest.mark.parametrize("passed, code", [(True, 0), (False, 1)])
def test_main_exit_code(monkeypatch, passed, code):
    monkeypatch.setattr(script, "check", lambda best_dir: passed)
    assert script.main(["check"]) == code


def test_main_exit_code_on_error(monkeypatch, capsys):
    def broken(best_dir):
        raise ValueError("thiếu seed")

    monkeypatch.setattr(script, "check", broken)
    assert script.main(["check"]) == 1
    assert "KHÔNG ĐẠT" in capsys.readouterr().out


def test_only_check_command():
    assert script.COMMANDS == ("check",)
    with pytest.raises(SystemExit):
        script.main(["test"])
