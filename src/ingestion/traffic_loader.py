"""Traffic ingestion: schema checks, sentinel cleaning, repeated hours, hourly grid and audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.core.mttrf_config import MAX_RAIN_MM, MIN_KELVIN, TARGET
from src.core.mttrf_contracts import MttrfDataError, TrafficRecords

SOURCE_HINT = "UCI 'Metro Interstate Traffic Volume' (id 492), Metro_Interstate_Traffic_Volume.csv.gz."
REQUIRED = {"holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main", "date_time", TARGET}


def read_traffic_file(path: Path) -> pd.DataFrame:
    """Read the raw file, parse time and check columns."""
    if not path.exists():
        raise MttrfDataError(f"Missing {path.name}. Source: {SOURCE_HINT}")
    frame = pd.read_csv(path, parse_dates=["date_time"])
    if not REQUIRED <= set(frame.columns):
        raise MttrfDataError(f"Unexpected columns in {path.name}: {list(frame.columns)}")
    return frame.sort_values("date_time", kind="stable").reset_index(drop=True)


def clean_sentinels(frame: pd.DataFrame) -> pd.DataFrame:
    """Temperatures at 0 K and rain over 100 mm in one hour become missing."""
    return frame.assign(temp=frame["temp"].where(frame["temp"] >= MIN_KELVIN),
                        rain_1h=frame["rain_1h"].where(frame["rain_1h"] <= MAX_RAIN_MM))


def spread_holidays(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw flag is set only on the midnight row; copy it to every hour of that date."""
    flagged = frame["holiday"].notna() & (frame["holiday"] != "None")
    holiday_dates = set(frame.loc[flagged, "date_time"].dt.normalize())
    return frame.assign(holiday_raw=flagged.astype(int),
                        holiday_day=frame["date_time"].dt.normalize().isin(holiday_dates).astype(int))


def add_calendar_and_lags(hourly: pd.DataFrame) -> pd.DataFrame:
    """Calendar columns, weather code, and volume 24 h and 168 h earlier on the regular grid."""
    stamp = hourly.index.to_series()
    codes = {name: i for i, name in enumerate(sorted(hourly["weather_main"].dropna().unique()))}
    return hourly.assign(hour=stamp.dt.hour, dayofweek=stamp.dt.dayofweek, month=stamp.dt.month,
                         dayofyear=stamp.dt.dayofyear, weather_code=hourly["weather_main"].map(codes),
                         lag_24h=hourly[TARGET].shift(24), lag_168h=hourly[TARGET].shift(168))


def build_hourly_grid(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the first row of each repeated hour and reindex on a complete hourly range."""
    unique = frame.drop_duplicates("date_time").set_index("date_time")
    grid = pd.date_range(unique.index.min(), unique.index.max(), freq="h", name="date_time")
    hourly = unique.reindex(grid)
    hourly[["holiday_raw", "holiday_day"]] = hourly[["holiday_raw", "holiday_day"]].fillna(0)
    return add_calendar_and_lags(hourly)


def audit_traffic(raw: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Repeated hours, missing hours, sentinels and holiday flag coverage."""
    repeated = raw["date_time"].duplicated()
    same_volume = raw[repeated | raw["date_time"].duplicated(keep="last")].groupby("date_time")[TARGET].nunique().eq(1)
    return pd.DataFrame([
        {"check": "raw rows", "value": len(raw)},
        {"check": "rows repeating an hour already present", "value": int(repeated.sum())},
        {"check": "repeated hours with identical volume (%)", "value": round(100 * float(same_volume.mean()), 1)},
        {"check": "hours in range", "value": len(hourly)},
        {"check": "hours missing", "value": int(hourly[TARGET].isna().sum())},
        {"check": "temperature at 0 K", "value": int((raw["temp"] < MIN_KELVIN).sum())},
        {"check": "rain over 100 mm in an hour", "value": int((raw["rain_1h"] > MAX_RAIN_MM).sum())},
        {"check": "rows with a holiday name (raw)", "value": int(raw["holiday_raw"].sum())},
        {"check": "hours on a holiday date (spread)", "value": int(np.nansum(hourly.loc[hourly[TARGET].notna(), "holiday_day"]))},
    ])


def load_traffic_records(raw_path: Path) -> TrafficRecords:
    """Read, clean, spread holidays, grid, and audit."""
    uncleaned = spread_holidays(read_traffic_file(raw_path))
    raw = clean_sentinels(uncleaned)
    hourly = build_hourly_grid(raw)
    return TrafficRecords(raw_rows=raw, hourly=hourly, audit_df=audit_traffic(uncleaned, hourly))
