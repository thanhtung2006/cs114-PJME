"""Fixture dùng chung. Test chỉ đọc file gốc và chỉ ghi vào thư mục tạm."""

import pandas as pd
import pytest

from config import settings as cfg
from src.preprocess import clean_data, file_sha256, load_raw


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    """Dữ liệu gốc, giữ nguyên nhãn và thứ tự dòng."""
    return load_raw()


@pytest.fixture(scope="session")
def raw_shifted(raw) -> pd.Series:
    """Tải gốc theo nhãn đã trừ 1 giờ, tính độc lập với preprocess, CHƯA gộp trùng và nội suy."""
    index = pd.DatetimeIndex(raw["Datetime"]) - pd.Timedelta(hours=1)
    return pd.Series(raw["PJME_MW"].to_numpy(), index=index).sort_index(kind="stable")


@pytest.fixture(scope="session")
def result(raw):
    """(bảng sạch, report) của preprocess."""
    return clean_data(raw, file_sha256(cfg.RAW_CSV))


@pytest.fixture(scope="session")
def clean(result) -> pd.DataFrame:
    """Bảng sạch."""
    return result[0]


@pytest.fixture(scope="session")
def report(result):
    """Report của preprocess."""
    return result[1]
