"""Tạo dự báo seasonal naive cho val và test: python entrypoint/run_baseline.py [--log]

Không có --log: chỉ in metric trên val, không tính metric trên test, không ghi results.
--log (test chính thức, mục 4.5, bản 27): sau khi tạo dự báo, ghi 1 dòng có cả val và test vào
results/naive.csv và results/naive_test_metrics.csv. Chỉ chạy khi FINAL_MODELS đã có cả xgb và
lstm, code đã commit, và chỉ chạy một lần (require_first_test_run, kiểm tra theo results).
"""

import argparse
import platform
import sys
from pathlib import Path

# Cho phép import config và src khi chạy script từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from config import settings  # noqa: E402
from src.evaluate import (  # noqa: E402
    evaluate, load_predictions, log_result, prediction_path, require_commit,
    require_first_test_run, save_predictions, save_test_metrics, seasonal_naive,
)
from src.make_samples import get_target_days, make_windows, to_predictions  # noqa: E402
from src.preprocess import load_clean  # noqa: E402

MODEL = "naive"


def run_baseline(clean: pd.DataFrame, cfg=settings) -> tuple[dict[str, Path], pd.DataFrame]:
    """Ghi file dự báo cho val và test; trả về (các đường dẫn, bảng metric trên val)."""
    target_days = get_target_days(clean, cfg)
    paths, predictions = {}, {}
    for split in cfg.EVAL_SPLITS:
        days = target_days.days[split]
        target_index = make_windows(clean, days).target_index
        predictions[split] = to_predictions(target_index, seasonal_naive(clean, days, cfg), clean)
        paths[split] = save_predictions(predictions[split], MODEL, split, clean, cfg=cfg)
    return paths, evaluate(predictions["val"], "val", clean, cfg)


def log_naive(clean: pd.DataFrame, cfg=settings) -> dict:
    """Test chính thức của naive: ghi 1 dòng có cả val và test, và bảng metric đầy đủ trên test.

    Đọc lại đúng file dự báo đã lưu. Naive không tune nên config là {} và n_configs là 0.
    """
    commit = require_first_test_run(MODEL, 1, cfg)
    preds = {split: load_predictions(prediction_path(MODEL, split, cfg=cfg), cfg) for split in cfg.EVAL_SPLITS}
    val_metrics = evaluate(preds["val"], "val", clean, cfg)
    test_metrics = evaluate(preds["test"], "test", clean, cfg, model=MODEL, allow_test=True)
    require_commit(cfg)                                # code không bị sửa trong lúc chạy
    row = log_result(
        MODEL, {}, val_metrics, loss=None, seed=None, n_configs=0, train_seconds=0.0,
        hardware=f"CPU {platform.processor()}", test_metrics=test_metrics, cfg=cfg,
    )
    save_test_metrics(MODEL, {None: test_metrics}, commit, cfg)
    return row


def main(argv: list[str] | None = None) -> None:
    """Chạy baseline và in kết quả; với --log thì ghi kết quả test chính thức của naive."""
    # Console Windows có thể không dùng UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tạo dự báo seasonal naive cho val và test.")
    parser.add_argument("--log", action="store_true", help="test chính thức: ghi results/naive.csv")
    log = parser.parse_args(argv).log

    if log:
        require_first_test_run(MODEL, 1)               # báo lỗi sớm, trước khi làm gì khác
    clean = load_clean()
    target_days = get_target_days(clean)
    print("Số ngày D:", {split: len(days) for split, days in target_days.days.items()})
    print(f"\nCác ngày bị loại ({len(target_days.excluded)}):")
    print(target_days.excluded.to_string(index=False))

    paths, metrics = run_baseline(clean)
    print("\nFile dự báo (đã kiểm tra bằng check_predictions):")
    for split, path in paths.items():
        print(f"  {split}: {path}")
    print("\nMetric của naive trên VAL (không tính các giờ imputed; mape: %, mae và rmse: MW):")
    print(metrics.round(2).to_string(index=False))
    if not log:
        print("\nChưa tính metric trên test.")
        return
    row = log_naive(clean)
    print("\nTest chính thức của naive (đã ghi results/naive.csv và results/naive_test_metrics.csv):")
    for name in ("val_mape", "test_mape", "test_mae", "test_rmse", "test_mape_2017"):
        print(f"  {name}: {row[name]:.4f}")


if __name__ == "__main__":
    main()
