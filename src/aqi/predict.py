"""Batch prediction: forecast tomorrow's mean PM2.5 from the latest registered model."""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import mlflow
import pandas as pd

from aqi import config
from aqi.features import feature_columns, make_features
from aqi.ingest import build_daily

# Enough history for the longest rolling window plus a margin.
LOOKBACK_DAYS = 30


def us_aqi_category(pm25: float) -> str:
    # US EPA 2024 breakpoints for 24h PM2.5 (µg/m³).
    for limit, label in [(9.0, "Good"), (35.4, "Moderate"),
                         (55.4, "Unhealthy for Sensitive Groups"),
                         (125.4, "Unhealthy"), (225.4, "Very Unhealthy")]:
        if pm25 <= limit:
            return label
    return "Hazardous"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-date", default=(date.today() - timedelta(days=1)).isoformat(),
                        help="Last complete day; the forecast is for the day after.")
    parser.add_argument("--model-version", default="latest")
    args = parser.parse_args()

    run_date = date.fromisoformat(args.run_date)
    if run_date >= date.today():
        raise SystemExit(f"--run-date must be a completed day (before {date.today()}).")
    daily = build_daily(run_date - timedelta(days=LOOKBACK_DAYS), run_date)
    feats = make_features(daily)
    run_ts = pd.Timestamp(run_date)
    if run_ts not in feats.index or pd.isna(feats.at[run_ts, "pm25_today"]):
        raise SystemExit(f"No complete PM2.5/weather data for {run_date} yet; pick an earlier --run-date.")
    row = feats.loc[[run_ts], feature_columns(feats)]

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    model_uri = f"models:/{config.MODEL_NAME}/{args.model_version}"
    model = mlflow.pyfunc.load_model(model_uri)
    pred = float(model.predict(row)[0])

    target_date = run_date + timedelta(days=1)
    out = row.assign(
        target_date=pd.Timestamp(target_date),
        pm25_pred=pred,
        aqi_category=us_aqi_category(pred),
        model_uri=model_uri,
    )
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.PREDICTIONS_DIR / f"{target_date.isoformat()}.parquet"
    out.to_parquet(out_path)
    print(f"{target_date}: PM2.5 ≈ {pred:.1f} µg/m³ ({us_aqi_category(pred)}) → {out_path}")


if __name__ == "__main__":
    main()
