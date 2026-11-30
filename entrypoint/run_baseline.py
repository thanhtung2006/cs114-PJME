"""Tạo dự báo seasonal naive cho val và test: python entrypoint/run_baseline.py

Chỉ in metric trên val. Không tính metric trên test.
"""

import sys
from pathlib import Path

# Cho phép import config và src khi chạy script từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from config import settings  # noqa: E402
from src.evaluate import evaluate, save_predictions, seasonal_naive  # noqa: E402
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


def main() -> None:
    """Chạy baseline và in kết quả."""
    # Console Windows có thể không dùng UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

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
    print("\nChưa tính metric trên test.")


if __name__ == "__main__":
    main()
