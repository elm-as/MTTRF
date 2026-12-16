"""Same-hour-last-week baseline and LightGBM, scored with shuffled folds and on the final year."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.core.mttrf_config import FEATURE_SETS, HONEST_SET, LGBM_NAME, NAIVE_NAME, TARGET, TEST_START, MttrfModelConfig
from src.features.traffic_features import has_scoring_inputs, select_traffic_features

SHUFFLED_RAW: str = "Shuffled 5-fold, raw rows"
SHUFFLED_UNIQUE: str = "Shuffled 5-fold, unique hours"
FORWARD_LABEL: str = "Train to Sep 2017, test final year"


def build_regressor(config: MttrfModelConfig) -> lgb.LGBMRegressor:
    """Fresh, unfitted LightGBM regressor."""
    return lgb.LGBMRegressor(
        n_estimators=config.lgbm_rounds, learning_rate=config.lgbm_learning_rate, num_leaves=config.lgbm_num_leaves,
        min_child_samples=config.lgbm_min_child_samples, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=config.seed, verbose=-1, n_jobs=4,
    )


def _long(frame: pd.DataFrame, labels: tuple[str, str, str], forecast: np.ndarray) -> pd.DataFrame:
    """Long-format forecast rows for one setting, feature set and model."""
    setting, feature_set, model = labels
    return pd.DataFrame({"setting": setting, "feature_set": feature_set, "model": model,
                         "date_time": frame["date_time"].to_numpy(), "holiday_day": frame["holiday_day"].to_numpy(),
                         "observed": frame[TARGET].to_numpy(), "forecast": forecast})


def build_raw_frame(raw_rows: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    """Raw rows, repeated hours included, joined to the calendar and lag columns of the hourly grid."""
    extra = hourly.drop(columns=[c for c in raw_rows.columns if c != "date_time" and c in hourly.columns],
                        errors="ignore").reset_index()
    joined = raw_rows.merge(extra, on="date_time", how="left")
    codes = hourly[["weather_main", "weather_code"]].dropna().drop_duplicates().set_index("weather_main")["weather_code"]
    return joined.assign(weather_code=joined["weather_main"].map(codes))


def predict_shuffled(frame: pd.DataFrame, setting: str, config: MttrfModelConfig) -> pd.DataFrame:
    """Out-of-fold LightGBM forecasts with shuffled folds on the honest feature set, plus the naive forecast."""
    rows = frame[has_scoring_inputs(frame)].reset_index(drop=True)
    features = select_traffic_features(rows, HONEST_SET)
    forecast = np.zeros(len(rows))
    for train_idx, test_idx in KFold(config.n_folds, shuffle=True, random_state=config.seed).split(rows):
        model = build_regressor(config).fit(features.iloc[train_idx], rows[TARGET].iloc[train_idx])
        forecast[test_idx] = model.predict(features.iloc[test_idx])
    return pd.concat([_long(rows, (setting, HONEST_SET, LGBM_NAME), forecast),
                      _long(rows, (setting, HONEST_SET, NAIVE_NAME), rows["lag_168h"].to_numpy())], ignore_index=True)


def predict_forward(hourly: pd.DataFrame, config: MttrfModelConfig) -> pd.DataFrame:
    """Fit on hours before October 2017 and forecast the final year, for every feature set."""
    frame = hourly.reset_index()
    is_test = frame["date_time"] >= pd.Timestamp(TEST_START)
    train = frame[~is_test & frame[TARGET].notna()]
    test = frame[is_test & has_scoring_inputs(frame)]
    parts = [_long(test, (FORWARD_LABEL, HONEST_SET, NAIVE_NAME), test["lag_168h"].to_numpy())]
    for feature_set in FEATURE_SETS:
        model = build_regressor(config).fit(select_traffic_features(train, feature_set), train[TARGET])
        parts.append(_long(test, (FORWARD_LABEL, feature_set, LGBM_NAME),
                           model.predict(select_traffic_features(test, feature_set))))
    return pd.concat(parts, ignore_index=True)
