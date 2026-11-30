"""Test cho entrypoint/run_baseline.py: ghi đủ hai file nhưng chỉ tính metric trên val."""

import numpy as np
from conftest import make_cfg

from entrypoint import run_baseline as rb
from src.evaluate import load_predictions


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
