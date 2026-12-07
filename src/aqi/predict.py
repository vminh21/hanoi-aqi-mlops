"""Batch prediction: forecast the next day's mean PM2.5 with the latest registered model.

Reads the local daily table, so run `make update` (or the daily flow) first.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import mlflow
import pandas as pd

from aqi import config
from aqi.features import feature_columns, make_features, missing_inputs
from aqi.train import model_input


@dataclass
class Forecast:
    target_date: date
    pm25: float
    category: str
    model_uri: str
    path: Path | None  # None when the forecast was not saved


def us_aqi_category(pm25: float) -> str:
    # US EPA 2024 breakpoints for 24h PM2.5 (µg/m³).
    for limit, label in [(9.0, "Good"), (35.4, "Moderate"),
                         (55.4, "Unhealthy for Sensitive Groups"),
                         (125.4, "Unhealthy"), (225.4, "Very Unhealthy")]:
        if pm25 <= limit:
            return label
    return "Hazardous"


def resolve_version(model_version: str = "latest") -> str:
    """Turn "latest" into the concrete registered version number, so outputs say which model made them."""
    if model_version != "latest":
        return model_version
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    versions = mlflow.MlflowClient().search_model_versions(f"name='{config.MODEL_NAME}'")
    if not versions:
        raise ValueError(f"No registered '{config.MODEL_NAME}' model yet; run `make train` first.")
    return str(max(int(v.version) for v in versions))


def build_input(daily: pd.DataFrame, run_date: date) -> pd.DataFrame:
    """The one-row feature frame for run_date, after checking its inputs are complete."""
    run_ts = pd.Timestamp(run_date)
    if missing := missing_inputs(daily, run_ts):
        raise ValueError(f"Data for {run_date} is incomplete (missing: {', '.join(missing)}); "
                         "run `make update` later or pick an earlier run date.")
    feats = make_features(daily)
    return feats.loc[[run_ts], feature_columns(feats)]


def predict_for(run_date: date, daily: pd.DataFrame | None = None,
                model_version: str = "latest", save: bool = True) -> Forecast:
    """Forecast day run_date + 1 from data up to and including run_date.

    With save=True the forecast is written to data/predictions/, the record of
    production forecasts. Pass save=False for what-if runs.
    """
    if run_date >= config.today():
        raise ValueError(f"run_date must be a completed day (before {config.today()}), got {run_date}.")
    if daily is None:
        daily = pd.read_parquet(config.RAW_PATH)
    row = build_input(daily, run_date)

    model_uri = f"models:/{config.MODEL_NAME}/{resolve_version(model_version)}"
    model = mlflow.pyfunc.load_model(model_uri)
    pred = float(model.predict(model_input(model, row))[0])

    target_date = run_date + timedelta(days=1)
    category = us_aqi_category(pred)
    out_path = None
    if save:
        out = row.assign(target_date=pd.Timestamp(target_date), pm25_pred=pred,
                         aqi_category=category, model_uri=model_uri)
        config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = config.PREDICTIONS_DIR / f"{target_date.isoformat()}.parquet"
        out.to_parquet(out_path)
    return Forecast(target_date, pred, category, model_uri, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-date", default=(config.today() - timedelta(days=1)).isoformat(),
                        help="Last complete day; the forecast is for the day after.")
    parser.add_argument("--model-version", default="latest")
    args = parser.parse_args()

    try:
        fc = predict_for(date.fromisoformat(args.run_date), model_version=args.model_version)
    except ValueError as err:
        raise SystemExit(str(err)) from None
    print(f"{fc.target_date}: PM2.5 ≈ {fc.pm25:.1f} µg/m³ ({fc.category}) → {fc.path}")


if __name__ == "__main__":
    main()
