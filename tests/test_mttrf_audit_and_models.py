"""Unit tests for MTTRF cleaning, holiday spreading, hourly grid, lags and scoring."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.core.mttrf_contracts import MttrfDataError
from src.evaluation.traffic_evaluation import score_forecasts
from src.ingestion.traffic_loader import build_hourly_grid, clean_sentinels, load_traffic_records, read_traffic_file, spread_holidays

RAW = Path(__file__).resolve().parent.parent / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv.gz"
HAS_DATA = RAW.exists()


def _toy(hours: int) -> pd.DataFrame:
    stamps = pd.date_range("2016-11-24", periods=hours, freq="h")
    return pd.DataFrame({"date_time": stamps, "holiday": ["Thanksgiving Day"] + [None] * (hours - 1),
                         "temp": [0.0] + [280.0] * (hours - 1), "rain_1h": [9000.0] + [0.0] * (hours - 1),
                         "snow_1h": 0.0, "clouds_all": 0, "weather_main": "Clear", "traffic_volume": range(hours)})


def test_missing_file_raises() -> None:
    with pytest.raises(MttrfDataError):
        read_traffic_file(Path("nope.csv"))


def test_sentinels_become_missing() -> None:
    clean = clean_sentinels(_toy(3))
    assert clean["temp"].isna().iloc[0] and clean["rain_1h"].isna().iloc[0] and clean["temp"].iloc[1] == 280.0


def test_holiday_spreads_to_whole_date_only() -> None:
    spread = spread_holidays(_toy(30))
    assert spread["holiday_raw"].sum() == 1 and spread["holiday_day"].sum() == 24


def test_grid_keeps_one_row_per_hour_and_lags_skip_gaps() -> None:
    frame = spread_holidays(_toy(200))
    frame = pd.concat([frame, frame.iloc[[5]]]).drop(index=[10]).sort_values("date_time")
    hourly = build_hourly_grid(frame)
    assert len(hourly) == 200 and hourly["traffic_volume"].isna().sum() == 1
    assert hourly["lag_24h"].iloc[34] == hourly["traffic_volume"].iloc[10] or pd.isna(hourly["lag_24h"].iloc[34])
    assert hourly["lag_168h"].iloc[199] == 31


def test_score_forecasts_mae_and_wape() -> None:
    scores = score_forecasts(pd.DataFrame({"observed": [100.0, 300.0], "forecast": [110.0, 270.0]}))
    assert scores["mae"] == 20.0 and scores["wape_pct"] == 10.0


@pytest.mark.skipif(not HAS_DATA, reason="raw file not present")
def test_real_file_audit() -> None:
    audit = load_traffic_records(RAW).audit_df.set_index("check")["value"]
    assert audit["raw rows"] == 48204 and audit["rows repeating an hour already present"] == 7629
    assert audit["temperature at 0 K"] == 10 and audit["rows with a holiday name (raw)"] == 61
