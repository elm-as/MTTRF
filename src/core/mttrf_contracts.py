"""Immutable domain contracts and custom exception for MTTRF."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class MttrfDataError(ValueError):
    """Raised when the raw file is missing or fails schema checks."""


@dataclass(frozen=True)
class TrafficRecords:
    """Raw rows (with repeated hours), one row per hour on a regular grid, and the audit table."""

    raw_rows: pd.DataFrame
    hourly: pd.DataFrame
    audit_df: pd.DataFrame


@dataclass(frozen=True)
class MttrfEvaluationReport:
    """Errors per setting, feature set and model; errors on holidays; gaps per year; a holiday week trace."""

    scores_df: pd.DataFrame
    holiday_df: pd.DataFrame
    gaps_df: pd.DataFrame
    trace_df: pd.DataFrame
