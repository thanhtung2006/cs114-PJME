"""Feature importance của cấu hình B cuối, chỉ trên val (mục 5B của docs).

CHỈ dùng để giải thích, không dùng để sửa feature hay cấu hình. 168 cột tải tương quan rất
mạnh nên SHAP bị chia sẻ giữa chúng: chỉ đọc SHAP theo khối (ngày D−k, calendar,
past_holidays) hoặc permutation theo nhóm, không đọc thứ hạng của từng cột.
Cách tính SHAP và permutation dùng lại đúng hàm của A.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

from config import xgb_raw_settings
from src.make_samples import Windows
from src.pipelines.xgboost_importance import VALUE_COLS, permutation_importance, shap_importance
from src.pipelines.xgboost_model import FitResult

SHAP_BLOCK_METHOD = "shap_block"           # tổng mean |SHAP| của các cột trong một khối


def shap_by_block(shap: pd.DataFrame, rcfg=xgb_raw_settings) -> pd.DataFrame:
    """Gộp bảng SHAP từng cột thành tổng mean |SHAP| của từng khối, ở mọi mức (chung, giờ, mùa)."""
    blocks = rcfg.SHAP_BLOCKS
    owner = {name: block for block, names in blocks.items() for name in names}
    if set(shap["name"]) != set(owner):
        raise ValueError("Cột trong bảng SHAP phải thuộc đúng một khối của SHAP_BLOCKS.")

    keys = ["unit", "level", "level_value"]
    table = shap.assign(block=shap["name"].map(owner))
    summed = table.groupby(keys + ["block"], sort=False)["value"].sum().reset_index()
    summed = summed.rename(columns={"block": "name"}).assign(method=SHAP_BLOCK_METHOD, repeat=None)
    # Giữ thứ tự khối như trong config
    summed["order"] = summed["name"].map({block: i for i, block in enumerate(blocks)})
    position = summed.groupby(keys, sort=False).ngroup()
    summed = summed.assign(position=position).sort_values(["position", "order"], kind="stable")
    return summed[VALUE_COLS].reset_index(drop=True).astype({"repeat": "Int64"})


def compute_raw_importance(
    fit: FitResult,
    val: Windows,
    target: str,
    score: Callable[[np.ndarray], float],
    rcfg=xgb_raw_settings,
) -> pd.DataFrame:
    """SHAP từng cột, SHAP gộp theo khối và permutation theo 4 nhóm của một lần train."""
    shap = shap_importance(fit, val.target_index, target)
    return pd.concat(
        [
            shap,
            shap_by_block(shap, rcfg),
            permutation_importance(fit, val.X_raw, target, score, xcfg=rcfg),
        ],
        ignore_index=True,
    )
