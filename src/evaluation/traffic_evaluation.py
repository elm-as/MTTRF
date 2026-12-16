"""MAE and WAPE per setting; errors on holiday dates; missing hours per year; a holiday week trace."""

from __future__ import annotations

import pandas as pd

from src.core.mttrf_config import TARGET
from src.core.mttrf_contracts import MttrfEvaluationReport
from src.modeling.traffic_models import FORWARD_LABEL

KEYS: list[str] = ["setting", "feature_set", "model"]
TRACE_START: str = "2017-11-18"
TRACE_END: str = "2017-11-28"


def score_forecasts(group: pd.DataFrame) -> pd.Series:
    """Mean absolute error and weighted absolute percentage error."""
    error = (group["forecast"] - group["observed"]).abs()
    return pd.Series({"hours": float(len(group)), "mae": float(error.mean()),
                      "wape_pct": float(100 * error.sum() / group["observed"].sum())})


def build_score_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Scores for every setting, feature set and model."""
    return forecasts.groupby(KEYS, sort=False).apply(score_forecasts, include_groups=False).reset_index()


def build_holiday_table(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Final-year MAE on holiday dates vs other dates."""
    part = forecasts[forecasts["setting"] == FORWARD_LABEL].assign(
        day_type=lambda f: f["holiday_day"].map({1: "Holiday", 0: "Other day"}))
    table = part.groupby(["feature_set", "model", "day_type"], sort=False).apply(score_forecasts, include_groups=False)
    return table.reset_index()


def build_gap_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """Missing hours per calendar year."""
    missing = hourly[TARGET].isna()
    table = pd.DataFrame({"hours": missing.groupby(hourly.index.year).size(), "missing": missing.groupby(hourly.index.year).sum()})
    return table.rename_axis("year").reset_index().assign(missing_pct=lambda t: 100 * t["missing"] / t["hours"])


def build_trace(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Observed volume and forecasts over the Thanksgiving 2017 week."""
    part = forecasts[(forecasts["setting"] == FORWARD_LABEL) & forecasts["date_time"].between(TRACE_START, TRACE_END)]
    return part.reset_index(drop=True)


def build_mttrf_evaluation_report(forecasts: pd.DataFrame, hourly: pd.DataFrame) -> MttrfEvaluationReport:
    """Assemble the evaluation tables."""
    return MttrfEvaluationReport(scores_df=build_score_table(forecasts), holiday_df=build_holiday_table(forecasts),
                                 gaps_df=build_gap_table(hourly), trace_df=build_trace(forecasts))
