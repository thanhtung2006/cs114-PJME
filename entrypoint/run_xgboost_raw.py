"""Chạy model B (XGBoost-raw) theo từng bước: python entrypoint/run_xgboost_raw.py <lệnh>

Các lệnh (mục 4.5 và 5B của docs):
  list      Chỉ in 16 cấu hình đã khai báo. Không đọc dữ liệu, không train, không ghi file
  baseline  Cấu hình #1: mốc, BASE_PARAMS của A, reg:squarederror
  tune      Cấu hình #2–16, theo đúng thứ tự khai báo
  final     Chọn cấu hình cuối, lưu dự báo val và feature importance

Chỉ dùng train và val, không dùng test. Phải commit code trước khi chạy (trừ list). Chạy lại
một lệnh thì dùng kết quả đã ghi; riêng final phải train lại vì không lưu file model.
"""

import argparse
import sys
from functools import partial
from pathlib import Path

# Cho phép import config và src khi chạy script từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import xgb_raw_settings as rcfg  # noqa: E402
from src.pipelines import xgboost_raw_experiment as experiment  # noqa: E402
from src.preprocess import load_clean  # noqa: E402

COMMANDS = ("list", "baseline", "tune", "final")


def print_list() -> None:
    """In 16 cấu hình. Không tạo Runner, nên không đọc dữ liệu và không ghi gì."""
    table = experiment.list_configs(rcfg)
    print(f"{len(table)} cấu hình của B (mục 5B), tối đa {rcfg.MAX_CONFIGS}:")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.to_string(index=False))
    print(
        "\nKhi tune, mọi cấu hình chỉ chạy seed 42. final_seeds là số seed nếu cấu hình được chọn "
        "làm cấu hình cuối hoặc nằm trong nhóm sát nhau: 3 nếu có lấy mẫu, 1 nếu không."
    )


def make_runner() -> experiment.Runner:
    """Runner của B: hàm train của A với hàm tạo feature thô, config của B."""
    from src.pipelines.xgboost_model import fit_model                # cần xgboost
    from src.pipelines.xgboost_raw_features import make_raw_features

    fit = partial(fit_model, make_features=make_raw_features)
    return experiment.Runner(load_clean(), fit, xcfg=rcfg)


def print_final(runner: experiment.Runner) -> None:
    """Chạy lệnh final và in kết quả."""
    from src.pipelines.xgboost_raw_importance import compute_raw_importance   # cần xgboost

    runs, reason, importance = experiment.run_final(runner, compute_raw_importance)
    mapes = [run.mape for run in runs]
    print(f"Cấu hình cuối: #{runs[0].config_no}. {reason}")
    print(experiment.trial_key(runs[0].trial))
    print(f"Các seed: {[run.seed for run in runs]}, overall MAPE: {[round(m, 4) for m in mapes]}")
    if len(mapes) > 1:
        print(f"Mean ± std (ddof=1): {np.mean(mapes):.4f} ± {np.std(mapes, ddof=1):.4f}")
    else:
        print("Cấu hình không lấy mẫu: chỉ có seed 42, không có ± std.")
    print("\nImportance (chỉ để giải thích), trung bình các seed, theo khối và theo nhóm:")
    overall = importance[
        (importance["level"] == "overall") & (importance["method"] != "shap")
    ]
    print(overall.groupby(["method", "unit", "name"], sort=False)["value"].mean().round(4).to_string())


def main(argv: list[str] | None = None) -> None:
    """Đọc lệnh, chạy bước tương ứng và in kết quả trên val."""
    # Console Windows có thể không dùng UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Chạy model B theo từng bước, chỉ dùng train và val.")
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(argv).command

    if command == "list":
        print_list()
        return

    runner = make_runner()
    runner.require_commit()                        # báo lỗi sớm nếu code chưa commit
    if command == "baseline":
        experiment.run_baseline(runner)
    elif command == "tune":
        experiment.run_tune(runner)
    else:
        print_final(runner)

    print("\nCác lần chạy (mape và special là MAPE trên VAL, %; special là nhóm special_days):")
    print(experiment.runs_table(runner).round(4).to_string(index=False))
    n_tried = len(runner.tried_configs())
    print(f"\nĐã dùng {n_tried}/{rcfg.MAX_CONFIGS} cấu hình. Chưa dùng test.")


if __name__ == "__main__":
    main()
