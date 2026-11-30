"""Chạy preprocess từ dòng lệnh: python entrypoint/run_preprocess.py [--raw FILE] [--out FILE]"""

import argparse
import sys
from pathlib import Path

# Cho phép import config và src khi chạy script từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import settings as cfg  # noqa: E402
from src.preprocess import format_report, run_preprocess  # noqa: E402


def main() -> None:
    """Đọc tham số, chạy preprocess và in report."""
    # Console Windows có thể không dùng UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Tiền xử lý dữ liệu PJME (mục 4.1 của docs).")
    parser.add_argument("--raw", type=Path, default=cfg.RAW_CSV, help="file gốc")
    parser.add_argument("--out", type=Path, default=cfg.CLEAN_CSV, help="file sạch")
    args = parser.parse_args()

    _, report, clean_sha256 = run_preprocess(args.raw, args.out)
    print(format_report(report))
    print()
    print("Mọi con số kỳ vọng trong config đều khớp.")
    print(f"Đã ghi file sạch        : {args.out}")
    print(f"SHA-256 file sạch       : {clean_sha256}")


if __name__ == "__main__":
    main()
