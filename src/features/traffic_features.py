"""Feature matrices for one feature set, and the rows every model is scored on."""

from __future__ import annotations

import pandas as pd

from src.core.mttrf_config import FEATURE_SETS, TARGET


def select_traffic_features(frame: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Columns of one feature set as floats (missing values kept for LightGBM)."""
    return frame[list(FEATURE_SETS[feature_set])].astype(float)


def has_scoring_inputs(frame: pd.DataFrame) -> pd.Series:
    """Rows with an observed volume and a volume one week earlier, so the naive forecast exists."""
    return frame[TARGET].notna() & frame["lag_168h"].notna()
