# Hanoi AQI MLOps

Each day, forecast the mean PM2.5 in Hanoi for the day after the last complete day, and run the whole lifecycle around it:
data ingestion, experiment tracking, model registry, scheduled batch prediction, and drift monitoring.

## Problem

Hanoi often has some of the worst air quality in Southeast Asia, especially from November to March.
A next-day PM2.5 forecast tells people whether to wear a mask, keep children indoors, or move outdoor activities.

- **Target:** mean PM2.5 (µg/m³) for day *t+1*, which is mapped to a US EPA AQI category.
- **Features:** only data known at the end of day *t*: PM2.5 lags and rolling means, daily weather, and the calendar of *t+1*.
- **Baseline:** "tomorrow = today". The model only counts if it beats this baseline.

## Data

| Source | What | Notes |
|---|---|---|
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | Hourly PM2.5 | Available from 2022-08-04 |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | Daily temperature, humidity, rain, wind | Archive reaches yesterday |

Both are free and need no API key.
**Caveat:** the PM2.5 values are *modelled* (CAMS global reanalysis/forecast on a ~0.4° grid), not measurements from a ground station.
They capture seasonal and synoptic patterns well but smooth out local peaks.
Swapping in station data, for example from OpenAQ, is listed in the roadmap.

## Current results

Time-based split: the last 180 days are the test set and the 180 days before them are validation.
The model is a `HistGradientBoostingRegressor`.
These numbers are as of 2026-12-07, on data from 2022-08-05 → 2026-12-06 (MLflow run `20277fc2`). Every `make train` updates them.

| Split | Model MAE | Baseline MAE |
|---|---|---|
| Valid | 11.24 | 14.38 |
| Test | 10.94 | 11.65 |

## Quick start

```bash
make setup     # tested on Python 3.12
make ingest    # download 2022-08 → yesterday into data/daily_raw.parquet
make train     # train, log to MLflow (sqlite), register model 'hanoi-pm25'
make predict   # forecast the day after the last complete day (normally today) → data/predictions/<date>.parquet
make test
make mlflow-ui # http://127.0.0.1:5000
```

Backfill a past day: `.venv/bin/python -m aqi.predict --run-date 2026-11-30`

## Project layout

```
src/aqi/
  config.py    location, paths, MLflow names
  ingest.py    Open-Meteo → daily table (retries on rate limits)
  features.py  leakage-safe feature engineering
  train.py     time split, baseline comparison, MLflow logging + registry
  predict.py   batch prediction with the registered model
tests/         feature leakage, lag and AQI-category tests
```

## Roadmap (one step per MLOps Zoomcamp module)

- [x] **01 Intro:** problem framing, baseline, and first model
- [x] **02 Experiment tracking:** MLflow tracking and model registry
- [ ] **02+ Tuning:** hyperparameter search (Optuna or hyperopt), comparing runs in MLflow, promoting the best one with an alias (`@champion`)
- [ ] **03 Orchestration:** a Prefect flow `ingest → predict` that runs daily, plus `retrain` that runs weekly, with task retries for network timeouts
- [ ] **04 Deployment:** Dockerize the batch job; optionally add a small FastAPI endpoint `/forecast`
- [ ] **05 Monitoring:** Evidently drift report of new feature rows against `reference.parquet`, actual-vs-predicted MAE when the next day arrives, metrics in Postgres, Grafana dashboard, and retrain when drift or MAE crosses a threshold
- [ ] **06 Best practices:** pre-commit (ruff), integration test, GitHub Actions CI, Terraform for cloud storage
- [ ] **Stretch:** station data from OpenAQ, multiple districts, weather *forecast* features for t+1
