import numpy as np
import pandas as pd

from aqi.monitor import forecast_vs_actual, health


def _setup(model_err: float, base_err: float, days: int = 10):
    idx = pd.date_range("2026-01-01", periods=days + 1, freq="D")
    daily = pd.DataFrame({"pm25_mean": np.full(days + 1, 40.0)}, index=idx)
    targets = idx[1:]
    preds = pd.DataFrame({"target_date": targets, "pm25_pred": 40.0 + model_err,
                          "pm25_today": 40.0 + base_err, "model_uri": "models:/hanoi-pm25/5"})
    # The newest forecast is for a day not observed yet.
    preds = pd.concat([preds, pd.DataFrame({"target_date": [targets[-1] + pd.Timedelta(days=1)],
                                            "pm25_pred": [1.0], "pm25_today": [1.0],
                                            "model_uri": ["models:/hanoi-pm25/5"]})])
    return daily, preds


def test_report_joins_actuals_and_ignores_unobserved_days():
    report = forecast_vs_actual(*_setup(model_err=2, base_err=5))
    assert pd.isna(report["actual"].iloc[-1])  # tomorrow is not known yet
    assert report["mae_7"].dropna().iloc[-1] == 2.0
    assert report["baseline_mae_7"].dropna().iloc[-1] == 5.0
    assert not health(report).alert


def test_alert_when_model_is_worse_than_baseline():
    assert health(forecast_vs_actual(*_setup(model_err=6, base_err=3))).alert


def test_not_enough_days_is_not_an_alert():
    h = health(forecast_vs_actual(*_setup(model_err=9, base_err=1, days=3)))
    assert h.mae_7 is None and not h.alert
