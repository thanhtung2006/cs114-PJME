"""Tune LSTM trên val: chạy các cấu hình, xếp hạng theo `overall` MAPE, rồi chạy 3 seed.

Quy tắc (mục 4.5 của docs):
- Chỉ dùng train và val. Không đọc, không đánh giá test.
- Mỗi cấu hình chạy seed 42. Các cấu hình đứng đầu sát nhau thì chạy 3 seed, chọn theo MAPE trung bình.
- Cấu hình cuối có đủ seed 42, 43, 44.
- Mỗi lần chạy (cấu hình, seed) ghi đúng 1 dòng bằng `log_result`, ghi ngay sau khi chạy xong.
- Ngân sách của C: 36 cấu hình khác nhau; chạy lại cùng cấu hình với seed khác không tính thêm.

Truyền `experiment_dir` để lưu thêm trọng số và số liệu vẽ hình (độc lập với results/ và predictions/):
- runs.csv: mỗi lần chạy 1 dòng (tham số, metric trên val, số epoch, thời gian).
- learning_curve.csv: `loss` và `val_loss` từng epoch (giá trị đã scale).
- models/config<NN>_seed<k>.keras: trọng số ở epoch tốt nhất của mọi lần chạy.
Sau `confirm_with_seeds` có thêm:
- top_configs.csv: các cấu hình đứng đầu theo MAPE val.
- best/: cấu hình được chọn, gồm config.json, scaler.json, và cho 3 seed: model_seed<k>.keras,
  pred_val_seed<k>.csv, learning_curve.csv, runs.csv.
"""

import itertools
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings as cfg
from src.evaluate import check_predictions, evaluate, get_git_commit, log_result, save_predictions
from src.make_samples import get_target_days, make_windows, to_predictions
from src.pipelines.lstm_pipeline import (
    base_config, build_data, calendar_table, check_data, fit_load_scaler,
    hardware_name, predict_mw, train_lstm,
)
from src.preprocess import load_clean

MAX_CONFIGS = 36                       # ngân sách của model C (mục 4.5, ngoại lệ 03/12/2026)
UNITS = (32, 64, 128)
DENSE_UNITS = (0, 64)
LOSSES = ("mae", "mse")
LEARNING_RATES = (2e-3, 1e-3, 5e-4)
# "Sát nhau" (mục 4.5): cách cấu hình tốt nhất không quá 0,05 điểm %, tối đa 3 cấu hình
CLOSE_PP = 0.05
CLOSE_TOL = 1e-9
MAX_CLOSE_CONFIGS = 3                  # tính cả cấu hình tốt nhất
RUNS_FILE = "runs.csv"
CURVE_FILE = "learning_curve.csv"
TOP_FILE = "top_configs.csv"
MODELS_DIR = "models"
BEST_DIR = "best"
TOP_N = 8
RELOAD_TOL_MW = 0.01                   # model nạp lại phải dự báo khớp lúc train


def make_config(**changes) -> dict:
    """Cấu hình mốc với một số tham số được đổi."""
    config = base_config()
    unknown = set(changes) - set(config)
    if unknown:
        raise ValueError(f"Tham số không có trong cấu hình mốc: {sorted(unknown)}")
    config.update(changes)
    return config


def grid(units=UNITS, dense_units=DENSE_UNITS, losses=LOSSES, learning_rates=(1e-3,)) -> list[dict]:
    """Mọi tổ hợp của các giá trị đã cho; các tham số khác giữ như cấu hình mốc."""
    return [
        make_config(units=u, dense_units=d, loss=loss, learning_rate=lr)
        for u, d, loss, lr in itertools.product(units, dense_units, losses, learning_rates)
    ]


class Tuner:
    """Giữ dữ liệu train/val và kết quả của các lần chạy trong một phiên."""

    def __init__(
        self,
        log_results: bool,
        n_configs_before: int = 0,
        experiment_dir: Path | str | None = None,
    ):
        """`n_configs_before`: số cấu hình khác đã thử ở các phiên trước, tính vào ngân sách.

        `experiment_dir`: thư mục lưu trọng số và số liệu. Thư mục cũ được đổi tên, không bị xóa.
        """
        if log_results:   # báo lỗi trước khi tốn thời gian train
            commit = get_git_commit(cfg)
            if commit == "unknown" or commit.endswith("-dirty"):
                raise RuntimeError(
                    f"git_commit = {commit!r}. Hãy commit code trước; trên Kaggle đặt PJME_GIT_COMMIT."
                )
        self.log_results = log_results
        self.n_configs_before = n_configs_before
        self.hardware = hardware_name()

        self.clean = load_clean()
        self.days = get_target_days(self.clean).days
        self.scaler = fit_load_scaler(self.clean)
        self.features = calendar_table(self.clean)

        self.configs: list[dict] = []                       # các cấu hình khác nhau đã chạy
        self.records: dict[tuple[int, int], dict] = {}      # (config_id, seed) -> kết quả
        self._data: dict[tuple, tuple] = {}

        self.experiment_dir = None if experiment_dir is None else Path(experiment_dir)
        if self.experiment_dir is not None:
            self._prepare_experiment_dir()

    # ---------------------------------------------------- File thử nghiệm
    def _prepare_experiment_dir(self) -> None:
        """Tạo thư mục trống. Nếu đã có kết quả của lần trước thì đổi tên để giữ lại."""
        folder = self.experiment_dir
        if (folder / RUNS_FILE).exists():
            backup = folder.with_name(f"{folder.name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
            folder.rename(backup)
            print("Kết quả của lần chạy trước được chuyển sang", backup)
        (folder / MODELS_DIR).mkdir(parents=True, exist_ok=True)
        ignore = folder.parent / ".gitignore"
        if folder.parent.name == "experiments" and not ignore.exists():
            ignore.write_text("*\n", encoding="utf-8")   # không đưa thư mục này lên git

    def _model_path(self, config_id: int, seed: int) -> Path:
        return self.experiment_dir / MODELS_DIR / f"config{config_id:02d}_seed{seed}.keras"

    def _append(self, name: str, table: pd.DataFrame) -> None:
        path = self.experiment_dir / name
        table.to_csv(path, mode="a", header=not path.exists(), index=False)

    def _write_run(self, config: dict, record: dict, history: dict) -> None:
        """Ghi ngay sau mỗi lần chạy: 1 dòng vào runs.csv và các epoch vào learning_curve.csv."""
        metrics = record["metrics"]
        special = metrics.loc[metrics["group"] == "special_days", "mape"]
        self._append(RUNS_FILE, pd.DataFrame([{
            "config_no": record["config_id"],
            "seed": record["seed"],
            "units": config["units"],
            "dense_units": config["dense_units"],
            "loss": config["loss"],
            "learning_rate": config["learning_rate"],
            "epochs": record["epochs"],
            "best_epoch": record["best_epoch"],
            "val_mape": record["mape"],
            "val_mae": record["mae"],
            "val_rmse": record["rmse"],
            "special_days_mape": special.iloc[0] if len(special) else np.nan,
            "train_seconds": record["seconds"],
            "hardware": self.hardware,
            "config": json.dumps(config, sort_keys=True),
        }]))
        self._append(CURVE_FILE, pd.DataFrame({
            "config_no": record["config_id"],
            "seed": record["seed"],
            "epoch": range(1, record["epochs"] + 1),
            "loss": history["loss"],
            "val_loss": history["val_loss"],
        }))

    def _write_best(self, config_id: int) -> None:
        """Gom mọi thứ của cấu hình được chọn vào best/, rồi nạp lại model để kiểm tra."""
        import keras

        best = self.experiment_dir / BEST_DIR
        best.mkdir(exist_ok=True)
        config = self.configs[config_id - 1]
        (best / "config.json").write_text(
            json.dumps({"config_no": config_id, "config": config}, indent=2), encoding="utf-8"
        )
        (best / "scaler.json").write_text(
            json.dumps({"mean": float(self.scaler.mean_[0]), "scale": float(self.scaler.scale_[0])}),
            encoding="utf-8",
        )
        for name in (RUNS_FILE, CURVE_FILE):
            table = pd.read_csv(self.experiment_dir / name)
            table[table["config_no"] == config_id].to_csv(best / name, index=False)

        _, val = self._get_data(config)
        for seed in cfg.FINAL_SEEDS:
            pred = self.records[(config_id, seed)]["pred"]
            pred.to_csv(best / f"pred_val_seed{seed}.csv", index=False)
            target = best / f"model_seed{seed}.keras"
            shutil.copyfile(self._model_path(config_id, seed), target)
            again = predict_mw(keras.models.load_model(target), val, self.scaler)
            again = to_predictions(val.target_index, again, self.clean)
            gap = np.abs(again["y_pred"].to_numpy() - pred["y_pred"].to_numpy()).max()
            status = "khớp" if gap <= RELOAD_TOL_MW else "KHÔNG KHỚP, cần kiểm tra"
            print(f"Nạp lại model seed {seed}: lệch tối đa {gap:.4f} MW ({status})")

    # ------------------------------------------------------------- Chạy
    def _get_data(self, config: dict):
        """Dựng train/val một lần cho mỗi bộ cột lịch."""
        key = (tuple(config["seq_cols"]), tuple(config["day_cols"]))
        if key not in self._data:
            sets = []
            for split in ("train", "val"):
                data = build_data(
                    make_windows(self.clean, self.days[split]), self.scaler, self.features,
                    config["seq_cols"], config["day_cols"],
                )
                check_data(data, split)
                sets.append(data)
            self._data[key] = tuple(sets)
        return self._data[key]

    def _config_id(self, config: dict) -> int:
        """Số thứ tự của cấu hình (từ 1); thêm mới nếu chưa chạy và còn ngân sách."""
        if config in self.configs:
            return self.configs.index(config) + 1
        total = self.n_configs_before + len(self.configs) + 1
        if total > MAX_CONFIGS:
            raise RuntimeError(
                f"Đây là cấu hình thứ {total}, vượt ngân sách {MAX_CONFIGS} (mục 4.5)."
            )
        self.configs.append(config)
        return len(self.configs)

    def run(self, config: dict, seed: int = cfg.SEED) -> dict:
        """Train, đánh giá trên val và ghi kết quả; bỏ qua nếu (cấu hình, seed) đã chạy."""
        import keras

        config_id = self._config_id(config)
        if (config_id, seed) in self.records:
            return self.records[(config_id, seed)]

        keras.backend.clear_session()
        train, val = self._get_data(config)
        model, history, seconds = train_lstm(train, val, config, seed=seed, verbose=0)
        pred = to_predictions(val.target_index, predict_mw(model, val, self.scaler), self.clean)
        check_predictions(pred, "val", self.clean)
        metrics = evaluate(pred, "val", self.clean)

        if self.log_results:
            log_result(
                "lstm", config, metrics, loss=config["loss"], seed=seed,
                n_configs=self.n_configs_before + len(self.configs),
                train_seconds=seconds, hardware=self.hardware,
            )

        overall = metrics[metrics["group"] == "overall"].iloc[0]
        record = {
            "config_id": config_id,
            "seed": seed,
            "units": config["units"],
            "dense_units": config["dense_units"],
            "loss": config["loss"],
            "lr": config["learning_rate"],
            "mape": overall["mape"],
            "mae": overall["mae"],
            "rmse": overall["rmse"],
            "epochs": len(history.history["val_loss"]),
            "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
            "seconds": seconds,
            "metrics": metrics,
            "pred": pred,
        }
        self.records[(config_id, seed)] = record
        if self.experiment_dir is not None:
            model.save(self._model_path(config_id, seed))
            self._write_run(config, record, history.history)
        print(
            f"#{config_id:02d} seed {seed} | units {config['units']:3d} | dense {config['dense_units']:2d} "
            f"| {config['loss']} | lr {config['learning_rate']:g} | MAPE {record['mape']:.3f}% "
            f"| epoch tốt nhất {record['best_epoch']}/{record['epochs']} | {seconds:.0f}s",
            flush=True,
        )
        return record

    def run_all(self, configs: list[dict]) -> pd.DataFrame:
        """Chạy các cấu hình với seed 42, trả về bảng xếp hạng."""
        for config in configs:
            self.run(config)
        return self.ranking()

    # --------------------------------------------------------- Xếp hạng
    def ranking(self) -> pd.DataFrame:
        """Xếp hạng theo `overall` MAPE trên val của seed 42."""
        columns = [
            "config_id", "units", "dense_units", "loss", "lr", "mape", "mae", "rmse",
            "best_epoch", "epochs",
        ]
        rows = [r for (_, seed), r in self.records.items() if seed == cfg.SEED]
        return pd.DataFrame(rows)[columns].sort_values("mape", kind="stable").reset_index(drop=True)

    def seed_summary(self, config_ids: list[int]) -> pd.DataFrame:
        """MAPE, MAE, RMSE trung bình và độ lệch chuẩn (ddof=1) qua các seed."""
        rows = []
        for config_id in config_ids:
            runs = pd.DataFrame([r for (i, _), r in self.records.items() if i == config_id])
            row = {"config_id": config_id, "n_seeds": len(runs)}
            for name in ("mape", "mae", "rmse"):
                row[f"{name}_mean"], row[f"{name}_std"] = runs[name].mean(), runs[name].std()
            rows.append(row)
        return pd.DataFrame(rows).sort_values("mape_mean", kind="stable").reset_index(drop=True)

    def top_table(self, n: int = TOP_N) -> pd.DataFrame:
        """`n` cấu hình đứng đầu theo MAPE val của seed 42, kèm mean ± std nếu đã chạy nhiều seed."""
        top = self.ranking().head(n)
        seeds = self.seed_summary([int(i) for i in top["config_id"]])
        columns = ["config_id", "n_seeds", "mape_mean", "mape_std"]
        table = top.merge(seeds[columns], on="config_id", how="left")
        table.insert(0, "rank", range(1, len(table) + 1))
        return table

    def confirm_with_seeds(self) -> tuple[int, pd.DataFrame]:
        """Chạy 3 seed cho cấu hình đứng đầu và các cấu hình sát nó; chọn theo MAPE trung bình.

        Nếu chỉ có cấu hình đứng đầu thì chọn nó; vẫn chạy đủ 3 seed vì đó là cấu hình cuối.

        Seed 42 đã chạy thì không chạy lại. Trả về (config_id được chọn, bảng mean ± std).
        """
        ranking = self.ranking()
        close = ranking["mape"] - ranking["mape"].iloc[0] <= CLOSE_PP + CLOSE_TOL
        candidates = [int(i) for i in ranking.loc[close, "config_id"].head(MAX_CLOSE_CONFIGS)]
        print(f"Các cấu hình chạy 3 seed (chênh không quá {CLOSE_PP} điểm %): {candidates}")
        for config_id in candidates:
            for seed in cfg.FINAL_SEEDS:
                self.run(self.configs[config_id - 1], seed=seed)
        summary = self.seed_summary(candidates)
        best_id = int(summary["config_id"].iloc[0])
        if self.experiment_dir is not None:
            self.top_table().to_csv(self.experiment_dir / TOP_FILE, index=False)
            self._write_best(best_id)
        return best_id, summary

    def save_final_predictions(self, config_id: int) -> list:
        """Lưu file dự báo val của cấu hình cuối, mỗi seed một file."""
        return [
            save_predictions(
                self.records[(config_id, seed)]["pred"], "lstm", "val", self.clean, seed=seed
            )
            for seed in cfg.FINAL_SEEDS
        ]
