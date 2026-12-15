"""Tiền xử lý dữ liệu gốc theo 7 bước ở mục 4.1 của docs."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import settings as cfg

SHIFT = pd.Timedelta(hours=cfg.LABEL_SHIFT_HOURS)
HOURS_PER_DAY = 24


@dataclass(frozen=True, eq=False)
class PreprocessReport:
    """Các con số của một lần tiền xử lý, để đối chiếu với notebook 00."""

    raw_sha256: str
    n_raw_rows: int
    n_raw_nan: int
    duplicates: pd.DataFrame       # mỗi dòng là một mốc trùng
    n_extra_rows: int              # số dòng dư do trùng nhãn
    missing: pd.DataFrame          # mỗi dòng là một mốc thiếu
    max_gap_hours: int             # đoạn thiếu liên tiếp dài nhất
    n_dropped_days: int
    n_hours: int
    n_days: int
    first: pd.Timestamp
    last: pd.Timestamp
    n_nan: int
    imputed_counts: dict[int, int]

    @property
    def n_duplicates(self) -> int:
        """Số mốc trùng."""
        return len(self.duplicates)

    @property
    def n_missing(self) -> int:
        """Số mốc thiếu."""
        return len(self.missing)


def file_sha256(path: Path) -> str:
    """Tính SHA-256 của một file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_raw_hash(raw_sha256: str) -> None:
    """Báo lỗi nếu file gốc không đúng phiên bản nhóm đang dùng."""
    expected = cfg.EXPECTED["raw_sha256"]
    if raw_sha256 != expected:
        raise ValueError(
            "SHA-256 của file gốc không khớp, dừng preprocess.\n"
            f"  Kỳ vọng: {expected}\n  Thực tế: {raw_sha256}\n"
            "Kiểm tra file có bị sửa hoặc bị đổi kiểu xuống dòng (LF/CRLF) không."
        )


def _check_raw_exists(path: Path) -> None:
    """Báo lỗi kèm hướng dẫn nếu không thấy file gốc."""
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy file gốc: {path}. Có thể đặt biến môi trường {cfg.ENV_RAW_CSV}."
        )


def load_raw(path: Path = cfg.RAW_CSV) -> pd.DataFrame:
    """Đọc file gốc và parse thời gian; giữ nguyên thứ tự dòng và nhãn gốc."""
    path = Path(path)
    _check_raw_exists(path)
    raw = pd.read_csv(path)
    expected_cols = [cfg.RAW_TIME_COL, cfg.LOAD_COL]
    if list(raw.columns) != expected_cols:
        raise ValueError(f"Cột của file gốc là {list(raw.columns)}, cần {expected_cols}.")
    raw[cfg.RAW_TIME_COL] = pd.to_datetime(raw[cfg.RAW_TIME_COL], format=cfg.RAW_DATETIME_FORMAT)
    return raw


def _duplicate_table(load: pd.Series) -> pd.DataFrame:
    """Lập bảng các mốc trùng kèm các giá trị gốc và trung bình."""
    dup = load[load.index.duplicated(keep=False)]
    rows = [
        {
            "raw_label": label + SHIFT,
            "label": label,
            "values": group.tolist(),
            "mean": group.mean(),
        }
        for label, group in dup.groupby(level=0)
    ]
    return pd.DataFrame(rows, columns=["raw_label", "label", "values", "mean"])


def clean_data(raw: pd.DataFrame, raw_sha256: str) -> tuple[pd.DataFrame, PreprocessReport]:
    """Chạy 7 bước tiền xử lý; trả về bảng sạch (cột tải và `imputed`) và report."""
    n_raw_nan = int(raw.isna().sum().sum())
    if n_raw_nan:
        raise ValueError(f"File gốc có {n_raw_nan} giá trị NaN. Kiểm tra lại dữ liệu đầu vào.")

    # Bước 1: sort (thời gian đã được parse trong load_raw)
    load = (
        raw.sort_values(cfg.RAW_TIME_COL, kind="stable")
        .set_index(cfg.RAW_TIME_COL)[cfg.LOAD_COL]
        .astype("float64")
    )

    # Bước 2: trừ 1 giờ, trước mọi thao tác dùng ngày hoặc giờ
    load.index = load.index - SHIFT

    # Bước 3: gộp mốc trùng bằng trung bình
    duplicates = _duplicate_table(load)
    n_extra_rows = int(load.index.duplicated().sum())
    merged = load.groupby(level=0).mean()

    # Bước 4: reindex thành chuỗi giờ liên tục, nội suy tuyến tính mốc thiếu
    full_index = pd.date_range(merged.index[0], merged.index[-1], freq=cfg.FREQ)
    if not merged.index.isin(full_index).all():
        raise ValueError("Có nhãn thời gian không nằm đúng đầu giờ.")
    missing_labels = full_index.difference(merged.index)
    gap_id = (missing_labels.to_series().diff() != pd.Timedelta(1, unit=cfg.FREQ)).cumsum()
    max_gap_hours = int(gap_id.value_counts().max()) if len(missing_labels) else 0

    clean = merged.reindex(full_index).interpolate(method="linear").to_frame(cfg.LOAD_COL)
    clean[cfg.IMPUTED_COL] = cfg.IMPUTED_ORIGINAL
    clean.loc[missing_labels, cfg.IMPUTED_COL] = cfg.IMPUTED_INTERPOLATED
    clean.loc[clean.index.isin(duplicates["label"]), cfg.IMPUTED_COL] = cfg.IMPUTED_AVERAGED

    # Bước 5: KHÔNG sửa giá trị giai đoạn Sandy (mốc nằm trong config)

    # Bước 6: bỏ các ngày không đủ 24 giờ
    days = clean.index.normalize()
    hours_in_day = clean.groupby(days)[cfg.LOAD_COL].transform("size")
    is_full_day = hours_in_day == HOURS_PER_DAY
    n_dropped_days = days[~is_full_day.to_numpy()].nunique()
    clean = clean[is_full_day]
    clean.index.name = cfg.TIME_COL

    # Bước 7: kiểm tra cuối
    validate_clean(clean)
    clean.index.freq = cfg.FREQ

    counts = clean[cfg.IMPUTED_COL].value_counts()
    report = PreprocessReport(
        raw_sha256=raw_sha256,
        n_raw_rows=len(raw),
        n_raw_nan=n_raw_nan,
        duplicates=duplicates,
        n_extra_rows=n_extra_rows,
        missing=pd.DataFrame({"raw_label": missing_labels + SHIFT, "label": missing_labels}),
        max_gap_hours=max_gap_hours,
        n_dropped_days=int(n_dropped_days),
        n_hours=len(clean),
        n_days=clean.index.normalize().nunique(),
        first=clean.index[0],
        last=clean.index[-1],
        n_nan=int(clean.isna().sum().sum()),
        imputed_counts={int(k): int(v) for k, v in counts.sort_index().items()},
    )
    return clean, report


def validate_clean(clean: pd.DataFrame) -> None:
    """Kiểm tra bảng sạch (bước 7); báo lỗi nếu sai bất kỳ điều kiện nào."""
    if list(clean.columns) != cfg.CLEAN_COLS:
        raise ValueError(f"Cột của bảng sạch là {list(clean.columns)}, cần {cfg.CLEAN_COLS}.")
    if clean.empty:
        raise ValueError("Bảng sạch không có dòng nào.")
    index = clean.index
    if not index.is_unique:
        raise ValueError("Index bị trùng.")
    if not index.is_monotonic_increasing:
        raise ValueError("Index không tăng dần.")
    if clean.isna().any().any():
        raise ValueError("Bảng sạch còn giá trị NaN.")
    full_index = pd.date_range(index[0], index[-1], freq=cfg.FREQ)
    if len(index) != len(full_index) or not (index == full_index).all():
        raise ValueError("Chuỗi giờ không liên tục.")
    if not (clean.groupby(index.normalize()).size() == HOURS_PER_DAY).all():
        raise ValueError(f"Có ngày không đủ {HOURS_PER_DAY} giờ.")
    allowed = {cfg.IMPUTED_ORIGINAL, cfg.IMPUTED_INTERPOLATED, cfg.IMPUTED_AVERAGED}
    if not set(clean[cfg.IMPUTED_COL].unique()) <= allowed:
        raise ValueError(f"Cột {cfg.IMPUTED_COL} có giá trị ngoài {sorted(allowed)}.")


def check_expected(report: PreprocessReport) -> None:
    """So report với các con số kỳ vọng trong config."""
    diffs = [
        f"  {key}: kỳ vọng {expected}, thực tế {getattr(report, key)}"
        for key, expected in cfg.EXPECTED.items()
        if getattr(report, key) != expected
    ]
    if diffs:
        raise ValueError("Report không khớp với notebook 00:\n" + "\n".join(diffs))


def format_report(report: PreprocessReport) -> str:
    """Trình bày report thành văn bản để in ra màn hình."""
    time_format = "%d/%m/%Y %H:%M"
    dup_lines = [
        f"  {r.raw_label:{time_format}} -> {r.label:{time_format}} | "
        f"{' và '.join(f'{v:.1f}' for v in r.values)} -> {r.mean:.1f} MW"
        for r in report.duplicates.itertuples(index=False)
    ]
    miss_lines = [
        f"  {r.raw_label:{time_format}} -> {r.label:{time_format}}"
        for r in report.missing.itertuples(index=False)
    ]
    n_by_code = report.imputed_counts
    lines = [
        "===== REPORT PREPROCESS =====",
        f"SHA-256 file gốc        : {report.raw_sha256}",
        f"Số dòng gốc             : {report.n_raw_rows}",
        f"Số NaN trong file gốc   : {report.n_raw_nan}",
        "",
        f"Mốc trùng: {report.n_duplicates} (dư {report.n_extra_rows} dòng), gộp bằng trung bình",
        "  (nhãn gốc -> nhãn đã trừ 1 giờ | các giá trị gốc -> trung bình)",
        *dup_lines,
        "",
        f"Mốc thiếu: {report.n_missing} (đoạn dài nhất {report.max_gap_hours} giờ), nội suy tuyến tính",
        "  (nhãn gốc -> nhãn đã trừ 1 giờ)",
        *miss_lines,
        "",
        f"Số ngày bị bỏ (thiếu giờ): {report.n_dropped_days}",
        f"Số giờ sau xử lý        : {report.n_hours} = {report.n_days} ngày x {HOURS_PER_DAY}",
        f"Kiểm tra phép tính      : {report.n_raw_rows} - {report.n_extra_rows} + {report.n_missing}"
        f" = {report.n_raw_rows - report.n_extra_rows + report.n_missing}",
        f"Mốc đầu (đã trừ 1 giờ)  : {report.first}",
        f"Mốc cuối (đã trừ 1 giờ) : {report.last}",
        f"Số NaN sau xử lý        : {report.n_nan}",
        f"Cột {cfg.IMPUTED_COL}             : "
        f"0 (gốc) = {n_by_code.get(cfg.IMPUTED_ORIGINAL, 0)}, "
        f"1 (nội suy) = {n_by_code.get(cfg.IMPUTED_INTERPOLATED, 0)}, "
        f"2 (gộp trung bình) = {n_by_code.get(cfg.IMPUTED_AVERAGED, 0)}",
        f"Giai đoạn Sandy         : {cfg.SANDY_START} -> {cfg.SANDY_END} (giữ nguyên giá trị)",
    ]
    return "\n".join(lines)


def save_clean(clean: pd.DataFrame, path: Path = cfg.CLEAN_CSV) -> str:
    """Ghi bảng sạch ra CSV với định dạng cố định; trả về SHA-256 của file."""
    validate_clean(clean)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = clean.to_csv(
        index_label=cfg.TIME_COL, date_format=cfg.RAW_DATETIME_FORMAT, lineterminator="\n"
    )
    # Ghi ra file tạm rồi mới thay, để lỗi giữa chừng không làm hỏng file cũ
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_bytes(text.encode("utf-8"))
    os.replace(tmp_path, path)
    return file_sha256(path)


def load_clean(path: Path = cfg.CLEAN_CSV) -> pd.DataFrame:
    """Đọc file sạch và kiểm tra lại; index là nhãn đã trừ 1 giờ."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy file sạch: {path}. Hãy chạy entrypoint/run_preprocess.py trước."
        )
    clean = pd.read_csv(path, float_precision="round_trip")
    clean[cfg.TIME_COL] = pd.to_datetime(clean[cfg.TIME_COL], format=cfg.RAW_DATETIME_FORMAT)
    clean = clean.set_index(cfg.TIME_COL)
    validate_clean(clean)
    clean.index.freq = cfg.FREQ
    return clean


def run_preprocess(
    raw_path: Path = cfg.RAW_CSV, out_path: Path = cfg.CLEAN_CSV
) -> tuple[pd.DataFrame, PreprocessReport, str]:
    """Chạy toàn bộ quy trình; chỉ ghi file khi mọi kiểm tra đều đạt.

    Trả về (bảng sạch, report, SHA-256 của file sạch).
    """
    raw_path, out_path = Path(raw_path), Path(out_path)
    if raw_path.resolve() == out_path.resolve():
        raise ValueError("File đầu ra trùng với file gốc, dừng để không ghi đè file gốc.")
    _check_raw_exists(raw_path)
    raw_sha256 = file_sha256(raw_path)
    check_raw_hash(raw_sha256)             # kiểm tra trước khi đọc nội dung
    clean, report = clean_data(load_raw(raw_path), raw_sha256)
    check_expected(report)
    return clean, report, save_clean(clean, out_path)
