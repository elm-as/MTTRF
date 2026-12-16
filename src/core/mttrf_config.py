"""Frozen configuration dataclasses, cleaning limits, feature sets and time split for MTTRF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RAW_FILE: str = "Metro_Interstate_Traffic_Volume.csv.gz"
TARGET: str = "traffic_volume"
TEST_START: str = "2017-10-01"
MIN_KELVIN: float = 200.0
MAX_RAIN_MM: float = 100.0
CALENDAR_COLUMNS: tuple[str, ...] = ("hour", "dayofweek", "month", "dayofyear")
LAG_COLUMNS: tuple[str, ...] = ("lag_24h", "lag_168h")
WEATHER_COLUMNS: tuple[str, ...] = ("temp", "rain_1h", "snow_1h", "clouds_all", "weather_code")
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "Calendar + lags, holiday as given": CALENDAR_COLUMNS + LAG_COLUMNS + ("holiday_raw",),
    "Calendar + lags, holiday whole day": CALENDAR_COLUMNS + LAG_COLUMNS + ("holiday_day",),
    "Same + observed weather": CALENDAR_COLUMNS + LAG_COLUMNS + ("holiday_day",) + WEATHER_COLUMNS,
}
HONEST_SET: str = "Calendar + lags, holiday whole day"
NAIVE_NAME: str = "Same hour last week"
LGBM_NAME: str = "LightGBM"


@dataclass(frozen=True)
class MttrfPathConfig:
    """Filesystem paths for the raw file, artifacts, and figures."""

    project_root: Path
    raw_path: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path


@dataclass(frozen=True)
class MttrfModelConfig:
    """Cross-validation and LightGBM settings."""

    n_folds: int = 5
    lgbm_rounds: int = 600
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_min_child_samples: int = 30
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Road palette."""

    page_bg: str = "#F8FAFC"
    surface_bg: str = "#FFFFFF"
    navy: str = "#111827"
    amber: str = "#D97706"
    teal: str = "#0F766E"
    rose: str = "#BE123C"
    slate: str = "#64748B"
    dpi: int = 300


@dataclass(frozen=True)
class MttrfPipelineConfig:
    """Master immutable configuration for MTTRF."""

    paths: MttrfPathConfig
    model: MttrfModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> MttrfPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = MttrfPathConfig(project_root=root, raw_path=root / "data" / "raw" / RAW_FILE, artifacts_dir=artifacts,
                                images_dir=root / "images", results_json_path=artifacts / "results.json")
        return cls(paths=paths, model=MttrfModelConfig(), theme=PlotThemeConfig())
