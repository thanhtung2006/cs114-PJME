"""Test cho phần chặn chạy test chính thức lần hai (mục 4.5, bản 27). Chỉ dùng file giả."""

import pandas as pd
import pytest
from conftest import make_cfg

from config import settings
from src import evaluate as ev

FINAL = {"xgb": {"loss": "reg:absoluteerror"}, "lstm": {"loss": "mae"}}


@pytest.fixture
def git_commit(monkeypatch):
    """Commit giả, có thể đổi trong test."""
    current = {"value": "abc123"}
    monkeypatch.setattr(ev, "get_git_commit", lambda *args, **kwargs: current["value"])
    return current


def toy_cfg(tmp_path, **overrides):
    values = {
        "RESULTS_DIR": tmp_path / "results",
        "PREDICTIONS_DIR": tmp_path / "predictions",
        "FINAL_MODELS": FINAL,
    }
    return make_cfg(**(values | overrides))


def write_results(cfg, model, n_tune, n_test):
    """results/<model>.csv giả: n_tune dòng tune (cột test trống) và n_test dòng có test."""
    rows = [{"model": model, "seed": 42}] * n_tune
    rows += [{"model": model, "seed": 42 + i, "test_mape": 3.0} for i in range(n_test)]
    path = cfg.RESULTS_DIR / f"{model}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).reindex(columns=cfg.RESULT_COLS).to_csv(path, index=False, lineterminator="\n")


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x", encoding="utf-8")


def test_no_rerun_reasons_in_real_config():
    assert settings.TEST_RERUN_REASONS == {}
    assert settings.TEST_METRICS_FILE.format(model="lstm") == "lstm_test_metrics.csv"


@pytest.mark.parametrize("model", ["xgb", "lstm", "naive"])
def test_first_run_is_allowed(tmp_path, git_commit, model):
    cfg = toy_cfg(tmp_path)
    write_results(cfg, model, n_tune=5, n_test=0)            # dòng tune không tính
    assert ev.require_first_test_run(model, 3, cfg) == "abc123"


@pytest.mark.parametrize("final", [{}, {"xgb": FINAL["xgb"]}, {"lstm": FINAL["lstm"]}])
def test_gate_must_be_open(tmp_path, git_commit, final):
    with pytest.raises(ev.LockedTestError, match="FINAL_MODELS"):
        ev.require_first_test_run("xgb", 3, toy_cfg(tmp_path, FINAL_MODELS=final))


@pytest.mark.parametrize("commit", ["abc123-dirty", "unknown"])
def test_code_must_be_committed(tmp_path, git_commit, commit):
    git_commit["value"] = commit
    with pytest.raises(ev.LockedTestError, match="commit"):
        ev.require_first_test_run("lstm", 3, toy_cfg(tmp_path))


@pytest.mark.parametrize(("model", "n_seeds"), [("xgb", 3), ("lstm", 3), ("naive", 1)])
def test_second_run_is_blocked_by_results(tmp_path, git_commit, model, n_seeds):
    cfg = toy_cfg(tmp_path)
    write_results(cfg, model, n_tune=2, n_test=n_seeds)
    with pytest.raises(ev.LockedTestError, match="chỉ chạy một lần"):
        ev.require_first_test_run(model, n_seeds, cfg)


@pytest.mark.parametrize("model", ["xgb", "lstm"])
@pytest.mark.parametrize("name", ["{model}_test_seed42.csv", "{model}_test.csv", "metrics"])
def test_second_run_is_blocked_by_files(tmp_path, git_commit, model, name):
    """Kể cả khi lần trước dừng giữa chừng và chưa ghi được dòng kết quả nào."""
    cfg = toy_cfg(tmp_path)
    path = ev.get_test_metrics_path(model, cfg) if name == "metrics" else cfg.PREDICTIONS_DIR / name.format(model=model)
    touch(path)
    with pytest.raises(ev.LockedTestError, match="Đã có file"):
        ev.require_first_test_run(model, 3, cfg)


def test_naive_only_checks_results(tmp_path, git_commit):
    """naive_test.csv có từ trước (run_baseline), nên không chặn naive theo file."""
    cfg = toy_cfg(tmp_path)
    touch(cfg.PREDICTIONS_DIR / "naive_test.csv")
    touch(ev.get_test_metrics_path("naive", cfg))
    assert ev.require_first_test_run("naive", 1, cfg) == "abc123"


def test_other_models_files_do_not_block(tmp_path, git_commit):
    cfg = toy_cfg(tmp_path)
    touch(cfg.PREDICTIONS_DIR / "xgb-raw_test_seed42.csv")
    touch(cfg.PREDICTIONS_DIR / "xgb_val_seed42.csv")
    assert ev.require_first_test_run("xgb", 3, cfg) == "abc123"


def test_rerun_needs_one_reason_per_extra_run(tmp_path, git_commit):
    cfg = toy_cfg(tmp_path, TEST_RERUN_REASONS={"lstm": ["Sửa lỗi đọc trọng số"]})
    write_results(cfg, "lstm", n_tune=3, n_test=0)
    with pytest.raises(ev.LockedTestError, match="cần đúng 3"):       # có lý do nhưng chưa chạy lần nào
        ev.require_first_test_run("lstm", 3, cfg)

    write_results(cfg, "lstm", n_tune=3, n_test=3)
    touch(cfg.PREDICTIONS_DIR / "lstm_test_seed42.csv")              # file cũ được ghi đè ở lần chạy lại
    assert ev.require_first_test_run("lstm", 3, cfg) == "abc123"

    write_results(cfg, "lstm", n_tune=3, n_test=6)                    # đã dùng hết lý do
    with pytest.raises(ev.LockedTestError, match="cần đúng 3"):
        ev.require_first_test_run("lstm", 3, cfg)


def test_rerun_reason_must_not_be_empty(tmp_path, git_commit):
    cfg = toy_cfg(tmp_path, TEST_RERUN_REASONS={"xgb": [" "]})
    with pytest.raises(ValueError, match="rỗng"):
        ev.require_first_test_run("xgb", 3, cfg)


# --------------------------------------------------------------- save_test_metrics
def metric_table(mape, with_year=True):
    rows = [{"group": "overall", "value": "all", "n_days": 2, "n_hours": 48, "mape": mape, "mae": 1.0, "rmse": 2.0}]
    if with_year:
        rows.append({"group": "year", "value": "2017", "n_days": 1, "n_hours": 24, "mape": mape, "mae": 1.0, "rmse": 2.0})
    return pd.DataFrame(rows, columns=ev.METRIC_COLS)


def test_save_test_metrics_writes_one_block_per_seed(tmp_path):
    cfg = toy_cfg(tmp_path)
    path = ev.save_test_metrics("lstm", {42: metric_table(3.0), 43: metric_table(3.1)}, "abc123", cfg)
    assert path == cfg.RESULTS_DIR / "lstm_test_metrics.csv"
    saved = pd.read_csv(path)
    assert list(saved.columns) == ev.TEST_METRICS_COLS
    assert list(saved["seed"]) == [42, 42, 43, 43] and set(saved["git_commit"]) == {"abc123"}
    assert list(saved["mape"]) == [3.0, 3.0, 3.1, 3.1]
    assert not list(cfg.RESULTS_DIR.glob("*.tmp"))


def test_save_test_metrics_for_naive_has_empty_seed(tmp_path):
    path = ev.save_test_metrics("naive", {None: metric_table(5.0)}, "abc123", toy_cfg(tmp_path))
    assert pd.read_csv(path)["seed"].isna().all()


def test_save_test_metrics_rejects_val_table(tmp_path):
    cfg = toy_cfg(tmp_path)
    with pytest.raises(ValueError, match="year"):
        ev.save_test_metrics("xgb", {42: metric_table(3.0, with_year=False)}, "abc123", cfg)
    assert not ev.get_test_metrics_path("xgb", cfg).exists()
