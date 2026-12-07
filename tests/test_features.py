import numpy as np
import pandas as pd

from aqi.features import TARGET, make_features
from aqi.predict import us_aqi_category


def _daily(n=30):
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "pm25_mean": np.arange(n, dtype=float),
        "pm25_max": np.arange(n, dtype=float) + 5,
        "temperature_2m_mean": 20.0,
        "relative_humidity_2m_mean": 80.0,
        "precipitation_sum": 0.0,
        "wind_speed_10m_max": 10.0,
        "wind_direction_10m_dominant": 90.0,
    }, index=idx)


def test_target_is_next_day_and_lags_look_back():
    feats = make_features(_daily())
    day = pd.Timestamp("2024-01-10")  # pm25 on this day = 9
    assert feats.loc[day, "pm25_today"] == 9
    assert feats.loc[day, TARGET] == 10
    assert feats.loc[day, "pm25_lag_1"] == 8
    assert feats.loc[day, "pm25_roll_3"] == 8  # mean(7, 8, 9)


def test_no_feature_uses_the_target_day():
    daily = _daily()
    base = make_features(daily)
    changed = daily.copy()
    changed.loc["2024-01-11", "pm25_mean"] = 999.0  # the target day of 2024-01-10
    feats = make_features(changed)
    cols = [c for c in feats.columns if c != TARGET]
    pd.testing.assert_series_equal(base.loc["2024-01-10", cols], feats.loc["2024-01-10", cols])


def test_missing_day_does_not_shift_lags():
    daily = _daily().drop(pd.Timestamp("2024-01-09"))
    feats = make_features(daily)
    assert np.isnan(feats.loc["2024-01-10", "pm25_lag_1"])


def test_aqi_category():
    assert us_aqi_category(5) == "Good"
    assert us_aqi_category(40) == "Unhealthy for Sensitive Groups"
    assert us_aqi_category(300) == "Hazardous"


def test_missing_inputs_flags_null_weather_and_missing_days():
    from aqi.features import missing_inputs
    daily = _daily()
    assert missing_inputs(daily, pd.Timestamp("2024-01-10")) == []
    daily.loc["2024-01-10", "precipitation_sum"] = np.nan
    assert missing_inputs(daily, pd.Timestamp("2024-01-10")) == ["precipitation_sum"]
    assert len(missing_inputs(daily, pd.Timestamp("2030-01-01"))) == 6


def test_forecast_features_are_optional():
    from aqi.features import FORECAST_COLS, make_features

    idx = pd.date_range("2024-01-01", periods=20, freq="D")
    daily = pd.DataFrame({c: 1.0 for c in ["pm25_mean", "pm25_max", "temperature_2m_mean",
                                          "relative_humidity_2m_mean", "precipitation_sum",
                                          "wind_speed_10m_max", "wind_direction_10m_dominant"]}, index=idx)
    feats = make_features(daily)  # an old table without forecast columns still works
    assert all(feats[c].isna().all() for c in FORECAST_COLS)
    with_fc = make_features(daily.assign(**{c: 2.0 for c in FORECAST_COLS}))
    assert (with_fc["fc_rain_change"] == 1.0).all()
