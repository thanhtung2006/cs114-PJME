"""Cấu hình cuối của model C (LSTM): python entrypoint/run_lstm_final.py check [--best-dir DIR]

Lệnh (mục 4.5 của docs, khai báo trước cách C dự báo test, bản 26):
  check  Kiểm tra trọng số đã lưu của 3 seed trước khi dự báo test. CHỈ dùng val:
         - SHA-256 của file sạch khớp giá trị lúc train.
         - best/config.json giống hệt cột config của 3 dòng (seed 42, 43, 44) trong results/lstm.csv.
         - Scaler fit lại trên train khớp best/scaler.json.
         - Với từng seed: nạp model_seed<k>.keras, dự báo val, so với best/pred_val_seed<k>.csv và
           predictions/lstm_val_seed<k>.csv (lệch tối đa RELOAD_TOL_MW = 0,01 MW), và MAPE của
           file dự báo đã lưu khớp val_mape trong results/lstm.csv.
         Không ghi file, không gọi log_result, không đọc test. Mã thoát 1 nếu có mục không đạt.

Chưa có lệnh dự báo test.
"""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

# Cho phép import config và src khi chạy script từ bất kỳ thư mục nào
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import settings  # noqa: E402

MODEL = "lstm"
COMMANDS = ("check",)
# SHA-256 của PJME_clean.csv lúc train C (ghi trong notebook của Hồng Bảo)
CLEAN_SHA256 = "ac7ca17a65038ebb4d84daff4a8582bfbe288b61c2c975b1c25448899d6ad54f"
DEFAULT_BEST_DIR = settings.OUTPUT_ROOT / "experiments" / "lstm_grid36" / "best"
RELOAD_TOL_MW = 0.01        # giống RELOAD_TOL_MW của lstm_tuning, không nới
SCALER_RTOL = 1e-12         # scaler fit lại trên cùng dữ liệu phải ra cùng số
MAPE_TOL = 1e-9             # MAPE của file đã lưu so với results/lstm.csv (điểm phần trăm)
TEST_COLS = ("test_mape", "test_mae", "test_rmse", "test_mape_2017")


# ------------------------------------------------------------- Các bước kiểm tra
def config_json(config: dict) -> str:
    """Cấu hình dạng JSON, cùng cách ghi với cột config của results (key theo thứ tự)."""
    return json.dumps(config, sort_keys=True, ensure_ascii=False)


def final_rows(results: pd.DataFrame, config: dict, cfg=settings) -> pd.DataFrame:
    """Các dòng của cấu hình cuối trong results/lstm.csv, đúng 1 dòng cho mỗi seed của FINAL_SEEDS.

    Chỉ nhận dòng tune (các cột test để trống). Báo lỗi nếu thiếu seed hoặc có seed lặp.
    """
    rows = results[(results["model"] == MODEL) & (results["config"] == config_json(config))]
    if rows[list(TEST_COLS)].notna().any().any():
        raise ValueError("Có dòng của cấu hình cuối đã có metric test; lệnh check chỉ dùng val.")
    seeds = sorted(rows["seed"].astype(int))
    if seeds != sorted(cfg.FINAL_SEEDS):
        raise ValueError(
            f"Cần đúng 1 dòng cho mỗi seed {list(cfg.FINAL_SEEDS)} của cấu hình trong config.json, "
            f"nhưng results có seed {seeds}."
        )
    return rows.set_index(rows["seed"].astype(int)).sort_index()


def scaler_gaps(scaler, saved: dict) -> dict:
    """Chênh lệch tương đối giữa scaler fit lại và scaler.json."""
    fitted = {"mean": float(scaler.mean_[0]), "scale": float(scaler.scale_[0])}
    return {key: abs(fitted[key] - saved[key]) / abs(saved[key]) for key in ("mean", "scale")}


def prediction_gap(new: pd.DataFrame, ref: pd.DataFrame, cfg=settings) -> float:
    """Lệch tối đa (MW) của y_pred. Báo lỗi nếu khác giờ hoặc khác y_true."""
    time_col, true_col, pred_col = cfg.PRED_COLS
    if len(new) != len(ref) or not (new[time_col].to_numpy() == ref[time_col].to_numpy()).all():
        raise ValueError("Hai bảng dự báo không cùng các giờ.")
    if not np.allclose(new[true_col].to_numpy(), ref[true_col].to_numpy(), rtol=0, atol=1e-9):
        raise ValueError("Hai bảng dự báo có y_true khác nhau.")
    return float(np.abs(new[pred_col].to_numpy() - ref[pred_col].to_numpy()).max())


def check_seed(
    pred: pd.DataFrame,
    refs: dict[str, pd.DataFrame],
    result_mape: float,
    score: Callable[[pd.DataFrame], float],
    cfg=settings,
) -> dict:
    """So dự báo val của model nạp lại với các file đã lưu, và MAPE của file đã lưu với results.

    `refs` đặt file dự báo của `best/` ở key đầu tiên; MAPE được tính trên file này.
    """
    row = {f"gap_{name}": prediction_gap(pred, ref, cfg) for name, ref in refs.items()}
    saved_mape = score(next(iter(refs.values())))
    row |= {
        "mape_results": result_mape,
        "mape_saved": saved_mape,
        "mape_reloaded": score(pred),
    }
    row["ok"] = bool(
        all(row[f"gap_{name}"] <= RELOAD_TOL_MW for name in refs)
        and abs(saved_mape - result_mape) <= MAPE_TOL
    )
    return row


# ---------------------------------------------------------------- Lệnh check
def run_check(
    best_dir: Path,
    clean_sha256: str,
    results: pd.DataFrame,
    predict_val: Callable[[dict, int], pd.DataFrame],
    scaler,
    load_preds: Callable[[Path], pd.DataFrame],
    score: Callable[[pd.DataFrame], float],
    cfg=settings,
) -> tuple[bool, dict, pd.DataFrame]:
    """Chạy mọi bước kiểm tra. Trả về (đạt hết, thông tin chung, bảng theo seed). Không ghi file.

    `predict_val(config, seed)` nạp model_seed<k>.keras và trả về bảng dự báo val (MW).
    `scaler` là scaler fit lại trên train, được so với best/scaler.json.
    """
    best_dir = Path(best_dir)
    saved = json.loads((best_dir / "config.json").read_text(encoding="utf-8"))
    config = saved["config"]
    rows = final_rows(results, config, cfg)

    gaps = scaler_gaps(scaler, json.loads((best_dir / "scaler.json").read_text(encoding="utf-8")))
    info = {
        "config_no": saved["config_no"],
        "clean_sha256": clean_sha256,
        "clean_ok": clean_sha256 == CLEAN_SHA256,
        "config_ok": True,                       # final_rows đã báo lỗi nếu không khớp
        "scaler_gaps": gaps,
        "scaler_ok": all(gap <= SCALER_RTOL for gap in gaps.values()),
    }

    table = []
    for seed in cfg.FINAL_SEEDS:
        refs = {
            "best": load_preds(best_dir / f"pred_val_seed{seed}.csv"),
            "predictions": load_preds(cfg.PREDICTIONS_DIR / f"{MODEL}_val_seed{seed}.csv"),
        }
        pred = predict_val(config, seed)
        table.append({"seed": seed} | check_seed(pred, refs, float(rows.loc[seed, "val_mape"]), score, cfg))
    table = pd.DataFrame(table)

    ok = info["clean_ok"] and info["scaler_ok"] and bool(table["ok"].all())
    return ok, info, table


def make_predictor(best_dir: Path, clean: pd.DataFrame, scaler):
    """Hàm dự báo val từ trọng số đã lưu (cần Keras). Chỉ dựng cửa sổ của val."""
    import keras

    from src.make_samples import get_target_days, make_windows, to_predictions
    from src.pipelines.lstm_pipeline import build_data, calendar_table, check_data, predict_mw

    windows = make_windows(clean, get_target_days(clean).days["val"])
    features = calendar_table(clean)

    def predict_val(config: dict, seed: int) -> pd.DataFrame:
        data = build_data(windows, scaler, features, config["seq_cols"], config["day_cols"])
        check_data(data, "val")
        keras.backend.clear_session()
        model = keras.models.load_model(Path(best_dir) / f"model_seed{seed}.keras")
        return to_predictions(data.target_index, predict_mw(model, data, scaler), clean)

    return predict_val


def print_report(ok: bool, info: dict, table: pd.DataFrame, best_dir: Path) -> None:
    """In kết quả kiểm tra."""
    print(f"Thư mục trọng số: {best_dir}")
    print(f"Cấu hình cuối: #{info['config_no']} (config.json khớp 3 dòng của results/lstm.csv)")
    print(f"SHA-256 file sạch: {info['clean_sha256']} ({'khớp' if info['clean_ok'] else 'KHÔNG KHỚP'})")
    gaps = ", ".join(f"{key} {gap:.2e}" for key, gap in info["scaler_gaps"].items())
    print(f"Scaler fit lại so với scaler.json (lệch tương đối): {gaps} ({'khớp' if info['scaler_ok'] else 'KHÔNG KHỚP'})")
    print(f"\nTheo seed (gap: lệch tối đa của y_pred, MW, ngưỡng {RELOAD_TOL_MW}; MAPE trên VAL, %):")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.6f}".format):
        print(table.to_string(index=False))
    mapes = table["mape_reloaded"]
    print(f"\nMAPE val của model nạp lại: {mapes.mean():.4f} ± {mapes.std(ddof=1):.4f} (mean ± std, ddof=1)")
    print("Kết quả: ĐẠT" if ok else "Kết quả: KHÔNG ĐẠT")
    print("Không ghi file, không ghi results, không dùng test.")


def check(best_dir: Path) -> bool:
    """Lệnh check trên dữ liệu thật."""
    from src.evaluate import evaluate, load_all_results, load_predictions
    from src.pipelines.lstm_pipeline import fit_load_scaler
    from src.preprocess import file_sha256, load_clean

    clean = load_clean()
    scaler = fit_load_scaler(clean)

    def score(pred: pd.DataFrame) -> float:
        metrics = evaluate(pred, "val", clean)
        return float(metrics.loc[metrics["group"] == "overall", "mape"].iloc[0])

    ok, info, table = run_check(
        best_dir=best_dir,
        clean_sha256=file_sha256(settings.CLEAN_CSV),
        results=load_all_results(),
        predict_val=make_predictor(best_dir, clean, scaler),
        scaler=scaler,
        load_preds=load_predictions,
        score=score,
    )
    print_report(ok, info, table, best_dir)
    return ok


def main(argv: list[str] | None = None) -> int:
    """Đọc lệnh và chạy. Trả về mã thoát: 0 nếu đạt, 1 nếu không."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Cấu hình cuối của model C, chỉ dùng val.")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--best-dir", type=Path, default=DEFAULT_BEST_DIR)
    args = parser.parse_args(argv)
    try:
        ok = check(args.best_dir)
    except (ValueError, FileNotFoundError) as error:
        print(f"Kết quả: KHÔNG ĐẠT ({error})")
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
