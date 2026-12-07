"""Turn the daily table into a supervised dataset.

Row for day t uses only information known at the end of day t.
Target is the mean PM2.5 of day t+1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 7]
ROLLING = [3, 7, 14]
TARGET = "target_pm25_next_day"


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

    # Calendar of the day being predicted (known in advance, no leakage).
    tomorrow = df.index + pd.Timedelta(days=1)
    doy = tomorrow.day_of_year
    feats["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feats["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    feats["dow_tomorrow"] = tomorrow.day_of_week

    feats[TARGET] = df["pm25_mean"].shift(-1)
    return feats


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c != TARGET]
