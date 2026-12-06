"""Chạy model A (XGBoost) theo từng bước: python entrypoint/run_xgboost.py <lệnh>

Các lệnh, theo đúng thứ tự (mục 4.5 và 5A của docs):
  baseline  Cấu hình #1: mốc 5A
  ablation  Cấu hình #2–5: ablation cộng dồn
  report    Bảng sai số trên val của cấu hình đang giữ, để chọn thay đổi do quan sát
  observe   Tối đa 2 thay đổi trong OBSERVED_CHANGES (khai báo và commit trước)
  tune      Đổi loss, rồi tune theo danh sách khai báo trước
  final     Chọn cấu hình cuối, lưu dự báo val và feature importance
  curve     Train lại cấu hình trong FINAL_MODELS, lưu loss của train và val ở mỗi vòng
  test      Test chính thức (mục 4.5, bản 27): train lại cấu hình trong FINAL_MODELS với mọi seed,
            kiểm tra best_iteration và dự báo val (lệch tối đa 0,01 MW), rồi mới dự báo test

Các lệnh từ baseline đến curve chỉ dùng train và val. Riêng lệnh test dùng tập test, chỉ chạy
khi FINAL_MODELS đã có cả xgb và lstm, và chỉ chạy một lần (require_first_test_run).
Phải commit code trước khi chạy. Chạy lại một lệnh thì dùng kết quả đã ghi; riêng report,
final, curve và test phải train lại vì không lưu file model.
"""

import argparse
import sys
from pathlib import Path

# Cho phép import config và src khi chạy script từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.pipelines import xgboost_experiment as experiment  # noqa: E402
from src.pipelines.xgboost_importance import compute_importance  # noqa: E402
from src.pipelines.xgboost_model import fit_model, make_a_features, predict_mw  # noqa: E402
from src.preprocess import load_clean  # noqa: E402

COMMANDS = ("baseline", "ablation", "report", "observe", "tune", "final", "curve", "test")


def print_final(runner: experiment.Runner) -> None:
    """Chạy lệnh final và in kết quả."""
    runs, reason, importance = experiment.run_final(runner, compute_importance)
    mapes = [run.mape for run in runs]
    print(f"Cấu hình cuối: #{runs[0].config_no}. {reason}")
    print(experiment.trial_key(runs[0].trial))
    print(f"Các seed: {[run.seed for run in runs]}, overall MAPE: {[round(m, 4) for m in mapes]}")
    if len(mapes) > 1:
        print(f"Mean ± std (ddof=1): {np.mean(mapes):.4f} ± {np.std(mapes, ddof=1):.4f}")
    print("\nImportance (chỉ để giải thích, không dùng để sửa bộ feature), trung bình các seed:")
    overall = importance[importance["level"] == "overall"]
    print(overall.groupby(["method", "unit", "name"])["value"].mean().round(4).to_string())


def print_curve(runner: experiment.Runner) -> None:
    """Chạy lệnh curve và in loss tại best_iteration của từng seed."""
    curve = experiment.run_curve(runner)
    best = {run.seed: run.best_iteration for run in runner.runs()
            if run.trial == runner.cfg.FINAL_MODELS[runner.xcfg.MODEL]}
    print("best_iteration và overall MAPE của mọi seed khớp số đã ghi. MAE (MW) tại best_iteration:")
    at_best = curve[curve["iteration"] == curve["seed"].map(best)]
    print(at_best.round(2).to_string(index=False))
    print(f"Số vòng đã ghi của từng seed: {curve['seed'].value_counts(sort=False).to_dict()}")


def predict_windows(fit, windows, trial: dict):
    """Dự báo (N, 24) ở MW cho một tập cửa sổ, chỉ dùng các cây đến best_iteration."""
    X = make_a_features(windows.X_raw, windows.target_index, trial)
    return predict_mw(fit.booster, X, fit.best_iteration, windows.X_raw, trial["target"])


def print_test(runner: experiment.Runner) -> None:
    """Chạy lệnh test và in kết quả theo seed."""
    from src.pipelines.xgboost_final_test import run_test

    table = run_test(runner, predict_windows)
    print("Test chính thức của A (mape: %; val_gap_mw: lệch tối đa của dự báo val khi train lại):")
    print(table.round(4).to_string(index=False))
    if len(table) > 1:
        for name in ("test_mape", "test_mape_2017"):
            values = table[name]
            print(f"{name}: {values.mean():.4f} ± {values.std(ddof=1):.4f} (mean ± std, ddof=1)")


def main(argv: list[str] | None = None) -> None:
    """Đọc lệnh, chạy bước tương ứng và in kết quả trên val."""
    # Console Windows có thể không dùng UTF-8
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Chạy model A theo từng bước; chỉ lệnh test dùng tập test.")
    parser.add_argument("command", choices=COMMANDS)
    command = parser.parse_args(argv).command

    runner = experiment.Runner(load_clean(), fit_model)
    runner.require_commit()                        # báo lỗi sớm nếu code chưa commit
    if command == "baseline":
        experiment.run_baseline(runner)
    elif command == "ablation":
        held = experiment.run_ablation(runner)
        print(f"Cấu hình đang giữ sau ablation: #{held.config_no}")
    elif command == "report":
        held, report = experiment.make_val_report(runner)
        print(f"Sai số trên VAL của cấu hình #{held.config_no} (mape: %, mae và rmse: MW):")
        print(report.round(3).to_string(index=False))
    elif command == "observe":
        held = experiment.run_observed(runner)
        print(f"Cấu hình đang giữ sau các thay đổi do quan sát: #{held.config_no}")
    elif command == "tune":
        experiment.run_tune(runner)
    elif command == "final":
        print_final(runner)
    elif command == "curve":
        print_curve(runner)
    else:
        print_test(runner)
        return

    print("\nCác lần chạy (mape và special là MAPE trên VAL, %; special là nhóm special_days):")
    print(experiment.runs_table(runner).round(4).to_string(index=False))
    n_tried = len(runner.tried_configs())
    print(f"\nĐã dùng {n_tried}/{runner.xcfg.MAX_CONFIGS} cấu hình. Chưa dùng test.")


if __name__ == "__main__":
    main()
