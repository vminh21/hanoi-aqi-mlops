"""Turn the daily table into a supervised dataset.

Row for day t uses only information known at the end of day t.
Target is the mean PM2.5 of day t+1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 7]
# Columns that must be present on a day for its row to be usable for prediction.
REQUIRED_DAILY = ["pm25_mean", "temperature_2m_mean", "relative_humidity_2m_mean",
                  "precipitation_sum", "wind_speed_10m_max", "wind_direction_10m_dominant"]
ROLLING = [3, 7, 14]
TARGET = "target_pm25_next_day"
# Optional next-day weather forecast columns written by ingest (row t holds the forecast for t+1).
FORECAST_COLS = ["fc_temp_next", "fc_rh_next", "fc_precip_next", "fc_wind_next"]


def make_features(daily: pd.DataFrame) -> pd.DataFrame:
    df = daily.copy().asfreq("D")  # missing days become NaN, so shifts stay calendar-correct
    feats = pd.DataFrame(index=df.index)

    feats["pm25_today"] = df["pm25_mean"]
    feats["pm25_max_today"] = df["pm25_max"]
    for lag in LAGS:
        feats[f"pm25_lag_{lag}"] = df["pm25_mean"].shift(lag)
    for win in ROLLING:
        feats[f"pm25_roll_{win}"] = df["pm25_mean"].rolling(win, min_periods=win).mean()

    for col in ["temperature_2m_mean", "relative_humidity_2m_mean",
                "precipitation_sum", "wind_speed_10m_max"]:
        feats[col] = df[col]
    rad = np.deg2rad(df["wind_direction_10m_dominant"])
    feats["wind_dir_sin"] = np.sin(rad)
    feats["wind_dir_cos"] = np.cos(rad)

    # Weather forecast for t+1, issued before t+1 (see ingest.NEXT_DAY_FORECAST). NaN if unavailable.
    for col in FORECAST_COLS:
        feats[col] = df[col] if col in df else np.nan
    feats["fc_rain_change"] = feats["fc_precip_next"] - feats["precipitation_sum"]
    feats["fc_wind_change"] = feats["fc_wind_next"] - feats["wind_speed_10m_max"]

    # Calendar of the day being predicted (known in advance, no leakage).
    tomorrow = df.index + pd.Timedelta(days=1)
    doy = tomorrow.day_of_year
    feats["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feats["dow_tomorrow"] = tomorrow.day_of_week

    feats[TARGET] = df["pm25_mean"].shift(-1)
    return feats


def missing_inputs(daily: pd.DataFrame, day: pd.Timestamp) -> list[str]:
    """Required columns that are absent or null for `day` (all of them if the day is missing)."""
    if day not in daily.index:
        return list(REQUIRED_DAILY)
    row = daily.loc[day]
    return [c for c in REQUIRED_DAILY if c not in row or pd.isna(row[c])]


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c != TARGET]
