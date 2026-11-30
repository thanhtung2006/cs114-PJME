"""Test cho preprocess.

Giá trị mong đợi được ghi thẳng ở đây, không lấy từ config, để phát hiện cả khi config sai.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import settings as cfg
from src import preprocess as pp

RAW_SHA256 = "4eb2b16d42bf07ec41ab55cb842191594cb69452725a6d3c0991658a628fde84"
SHIFT = pd.Timedelta(hours=1)

# Nhãn GỐC
DUPLICATE_LABELS = [
    "2014-11-02 02:00", "2015-11-01 02:00", "2016-11-06 02:00", "2017-11-05 02:00",
]
SPRING_DAYS = [
    "2002-04-07", "2003-04-06", "2004-04-04", "2005-04-03", "2006-04-02", "2007-03-11",
    "2008-03-09", "2009-03-08", "2010-03-14", "2011-03-13", "2012-03-11", "2013-03-10",
    "2014-03-09", "2015-03-08", "2016-03-13", "2017-03-12", "2018-03-11",
]
FALL_DAYS = [
    "2002-10-27", "2003-10-26", "2004-10-31", "2005-10-30", "2006-10-29", "2007-11-04",
    "2008-11-02", "2009-11-01", "2010-11-07", "2011-11-06", "2012-11-04", "2013-11-03",
]
MISSING_LABELS = (
    [f"{day} 03:00" for day in SPRING_DAYS]
    + [f"{day} 02:00" for day in FALL_DAYS]
    + ["2010-12-10 00:00"]
)


def to_index(labels: list[str]) -> pd.DatetimeIndex:
    """Đổi danh sách nhãn thành DatetimeIndex đã sắp xếp."""
    return pd.DatetimeIndex(labels).sort_values()


# ------------------------------------------------------------ Cấu trúc chuỗi
def test_index_is_continuous(clean):
    assert clean.index.is_unique
    assert clean.index.is_monotonic_increasing
    assert (clean.index[1:] - clean.index[:-1] == SHIFT).all()


def test_every_day_has_24_hours(clean):
    hours = clean.groupby(clean.index.normalize()).size()
    assert len(hours) == 6058
    assert (hours == 24).all()


def test_no_nan(clean):
    assert not clean.isna().any().any()


def test_size_and_range(clean):
    assert len(clean) == 145_392
    assert clean.index[0] == pd.Timestamp("2002-01-01 00:00")
    assert clean.index[-1] == pd.Timestamp("2018-08-02 23:00")


# ------------------------------------------------------ Mốc trùng, mốc thiếu
def test_duplicate_labels(report):
    assert len(DUPLICATE_LABELS) == 4
    assert list(report.duplicates["raw_label"]) == list(to_index(DUPLICATE_LABELS))
    assert list(report.duplicates["label"]) == list(to_index(DUPLICATE_LABELS) - SHIFT)
    assert report.n_extra_rows == 4


def test_missing_labels(report):
    assert len(MISSING_LABELS) == 30
    assert list(report.missing["raw_label"]) == list(to_index(MISSING_LABELS))
    assert list(report.missing["label"]) == list(to_index(MISSING_LABELS) - SHIFT)
    assert report.max_gap_hours == 1


def test_report_numbers(report):
    assert report.raw_sha256 == RAW_SHA256
    assert report.n_raw_rows == 145_366
    assert report.n_raw_nan == 0
    assert report.n_dropped_days == 0
    assert (report.n_hours, report.n_days, report.n_nan) == (145_392, 6_058, 0)
    pp.check_expected(report)


def test_format_report_lists_every_label(report):
    text = pp.format_report(report)
    assert RAW_SHA256 in text
    for label in DUPLICATE_LABELS + MISSING_LABELS:
        assert f"{pd.Timestamp(label):%d/%m/%Y %H:%M} -> " in text


# --------------------------------------------------------------- Cột imputed
def test_imputed_counts(clean):
    counts = clean["imputed"].value_counts().to_dict()
    assert counts == {0: 145_358, 1: 30, 2: 4}


def test_imputed_marks_exact_hours(clean):
    interpolated = clean.index[clean["imputed"] == 1]
    averaged = clean.index[clean["imputed"] == 2]
    assert list(interpolated) == list(to_index(MISSING_LABELS) - SHIFT)
    assert list(averaged) == list(to_index(DUPLICATE_LABELS) - SHIFT)


def test_imputed_finds_only_sample_to_drop(clean):
    """Quy tắc mục 4.2: giờ 23:00 ngày D−1 có imputed = 1 thì loại ngày D."""
    last_hours = clean[(clean.index.hour == 23) & (clean["imputed"] == 1)]
    days = list(last_hours.index.normalize() + pd.Timedelta(days=1))
    assert days == [pd.Timestamp("2010-12-10")]


# --------------------------------------------------------------- Giá trị tải
def test_original_values_unchanged(clean, raw_shifted):
    original = clean.loc[clean["imputed"] == 0, "PJME_MW"]
    expected = raw_shifted.loc[original.index]
    assert len(expected) == len(original)
    np.testing.assert_array_equal(original.to_numpy(), expected.to_numpy())


def test_sandy_values_unchanged(clean, raw_shifted):
    sandy = clean.loc["2012-10-29 00:00":"2012-11-02 23:00"]
    expected = raw_shifted.loc["2012-10-29 00:00":"2012-11-02 23:00"]
    assert len(sandy) == len(expected) == 120
    assert (sandy["imputed"] == 0).all()
    assert sandy.index.equals(expected.index)
    np.testing.assert_array_equal(sandy["PJME_MW"].to_numpy(), expected.to_numpy())


def test_spikes_2002_unchanged(clean):
    assert clean.at[pd.Timestamp("2002-03-28 17:00"), "PJME_MW"] == 34_714
    assert clean.at[pd.Timestamp("2002-11-19 04:00"), "PJME_MW"] == 32_332


def test_averaged_values(clean, raw_shifted):
    for label in to_index(DUPLICATE_LABELS) - SHIFT:
        values = raw_shifted.loc[label]
        assert len(values) == 2
        assert clean.at[label, "PJME_MW"] == values.sum() / 2


def test_interpolated_values(clean, raw_shifted):
    for label in to_index(MISSING_LABELS) - SHIFT:
        neighbors = raw_shifted.loc[label - SHIFT] + raw_shifted.loc[label + SHIFT]
        assert clean.at[label, "PJME_MW"] == neighbors / 2


# ------------------------------------------------------ Ghi file, chạy lại
def test_run_twice_gives_identical_file(tmp_path):
    raw_before = pp.file_sha256(cfg.RAW_CSV)
    out = tmp_path / "PJME_clean.csv"

    _, _, first_sha = pp.run_preprocess(cfg.RAW_CSV, out)
    first_bytes = out.read_bytes()
    _, _, second_sha = pp.run_preprocess(cfg.RAW_CSV, out)

    assert out.read_bytes() == first_bytes
    assert first_sha == second_sha == pp.file_sha256(out)
    assert b"\r" not in first_bytes
    assert first_bytes.startswith(b"datetime,PJME_MW,imputed\n")
    assert [p.name for p in tmp_path.iterdir()] == ["PJME_clean.csv"]   # không sót file tạm
    assert pp.file_sha256(cfg.RAW_CSV) == raw_before == RAW_SHA256


def test_save_and_load_round_trip(clean, tmp_path):
    out = tmp_path / "PJME_clean.csv"
    pp.save_clean(clean, out)
    pd.testing.assert_frame_equal(pp.load_clean(out), clean, check_exact=True)


def test_wrong_hash_stops_and_keeps_old_file(tmp_path):
    crlf_raw = tmp_path / "raw_crlf.csv"
    crlf_raw.write_bytes(Path(cfg.RAW_CSV).read_bytes().replace(b"\n", b"\r\n"))
    out = tmp_path / "PJME_clean.csv"
    out.write_bytes(b"old file")

    with pytest.raises(ValueError, match="SHA-256"):
        pp.run_preprocess(crlf_raw, out)
    assert out.read_bytes() == b"old file"


def test_output_must_differ_from_raw():
    with pytest.raises(ValueError, match="trùng với file gốc"):
        pp.run_preprocess(cfg.RAW_CSV, cfg.RAW_CSV)
    assert pp.file_sha256(cfg.RAW_CSV) == RAW_SHA256


def test_missing_raw_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="PJME_RAW_CSV"):
        pp.run_preprocess(tmp_path / "none.csv", tmp_path / "out.csv")


# ------------------------------------------------------- Các bước kiểm tra
def test_check_expected_detects_difference(raw):
    _, report = pp.clean_data(raw.iloc[:-1], RAW_SHA256)
    with pytest.raises(ValueError, match="n_raw_rows"):
        pp.check_expected(report)


def test_incomplete_days_are_dropped():
    """Bước 6: ngày đầu và ngày cuối thiếu giờ thì bị bỏ."""
    labels = pd.date_range("2020-01-01 05:00", "2020-01-04 10:00", freq="h")
    raw = pd.DataFrame({"Datetime": labels, "PJME_MW": np.arange(len(labels), dtype=float)})
    clean, report = pp.clean_data(raw, "test")
    assert report.n_dropped_days == 2
    assert clean.index[0] == pd.Timestamp("2020-01-02 00:00")
    assert clean.index[-1] == pd.Timestamp("2020-01-03 23:00")


def test_raw_nan_is_rejected(raw):
    broken = raw.copy()
    broken.loc[10, "PJME_MW"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        pp.clean_data(broken, RAW_SHA256)


def break_nan(df):
    df.iloc[5, 0] = np.nan
    return df


def break_imputed(df):
    df.iloc[5, 1] = 9
    return df


def break_off_grid(df):
    """Lệch một nhãn 30 phút: vẫn tăng dần, không trùng và đủ số dòng."""
    index = df.index.to_numpy().copy()
    index[5] += np.timedelta64(30, "m")
    return df.set_axis(pd.DatetimeIndex(index))


@pytest.mark.parametrize(
    ("break_frame", "message"),
    [
        (break_nan, "NaN"),
        (break_imputed, "imputed"),
        (break_off_grid, "không liên tục"),
        (lambda df: df.drop(df.index[5]), "không liên tục"),
        (lambda df: df.iloc[1:], "24 giờ"),
        (lambda df: df.iloc[::-1], "không tăng dần"),
        (lambda df: pd.concat([df.iloc[:1], df]), "trùng"),
        (lambda df: df[["PJME_MW"]], "Cột"),
        (lambda df: df.iloc[:0], "không có dòng"),
    ],
)
def test_validate_clean_detects_errors(clean, break_frame, message):
    sample = clean.iloc[:48].copy()
    pp.validate_clean(sample)
    with pytest.raises(ValueError, match=message):
        pp.validate_clean(break_frame(sample))
