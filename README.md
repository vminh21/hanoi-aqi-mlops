# Hanoi AQI MLOps

**A daily next-day PM2.5 forecast for Hanoi, with a production-style ML pipeline around the model.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-0194E2?logo=mlflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/status-in%20progress-yellow)
![License](https://img.shields.io/badge/license-MIT-green)

![Model forecast vs actual PM2.5 on the test period](images/test_forecast.png)

## Why

Hanoi regularly ranks among the most polluted cities in Southeast Asia, especially in the dry season from November to March.
A reliable next-day PM2.5 forecast lets people plan ahead: wear a mask, keep children indoors, or move outdoor activities.

This is my capstone project for [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp).
The goal is less about the best possible model and more about the lifecycle around it: ingestion, experiment tracking, model registry, scheduled batch prediction, monitoring, and retraining.

## How it works

```mermaid
flowchart LR
    A[Open-Meteo<br/>Air Quality API] --> C[ingest.py<br/>hourly → daily]
    B[Open-Meteo<br/>Weather Archive] --> C
    C --> D[(daily_raw.parquet)]
    D --> E[features.py<br/>lags, rolling means,<br/>weather, calendar]
    E --> F[train.py]
    F --> G[(MLflow<br/>tracking + registry)]
    G --> H[predict.py<br/>daily batch job]
    H --> I[(predictions)]
    I -.-> J[Evidently + Grafana<br/>monitoring]
    J -.-> F

    classDef planned stroke-dasharray: 5 5,color:#888
    class J planned
```

<sub>Dashed = planned (see [Roadmap](#roadmap)).</sub>

| | |
|---|---|
| **Target** | Mean PM2.5 (µg/m³) of day *t+1*, mapped to a [US EPA AQI category](https://www.airnow.gov/aqi/aqi-basics/) |
| **Features** | Only data known at the end of day *t*: today's PM2.5 mean and max, lags (1, 2, 3, 7 days), rolling means (3, 7, 14 days), daily weather (temperature, humidity, rain, wind speed and direction), and the season and weekday of *t+1* |
| **Model** | `HistGradientBoostingRegressor` (scikit-learn) |
| **Validation** | Time-based split: the last 180 days are the test set and the 180 days before them are validation. Nothing is shuffled. |
| **Baseline** | "Tomorrow = today". PM2.5 is highly persistent, so a model has to beat this to be worth deploying. |

## Results

| Split | Model MAE (µg/m³) | Baseline MAE | MAE reduction |
|---|---|---|---|
| Validation | **11.24** | 14.38 | 22% |
| Test | **10.94** | 11.65 | 6% |

<sub>As of 2026-12-07. Trained on data from 2022-08-05 to 2026-12-06 (MLflow run `20277fc2`). Every `make train` refreshes these numbers.</sub>

The model beats the baseline on both splits, but only narrowly on test.
The chart shows that it still lags sudden spikes, much as the baseline does, likely because today's data carries little signal about tomorrow's jump.
Adding the weather *forecast* for day *t+1* as a feature is the most promising next step.

## Data

| Source | Variables | Coverage |
|---|---|---|
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | Hourly PM2.5 | 2022-08-04 → now |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | Daily temperature, humidity, precipitation, wind | Up to yesterday |

Both APIs are free and need no API key. A day is kept only if at least 18 of its 24 hourly PM2.5 values are present.

> **Caveat:** the PM2.5 values are *modelled* by [CAMS](https://atmosphere.copernicus.eu/) (Copernicus Atmosphere Monitoring Service) on a ~0.4° global grid, not measured by ground stations.
> They follow day-to-day weather-driven swings but smooth out local peaks.
> They also barely show the dry-season peak that Hanoi is known for: across 2022-08 → 2026-12, monthly means only range from 40 to 58 µg/m³, and summer months sit close to winter ones.
> That is the main reason switching to ground-station data from OpenAQ is on the roadmap.

## Quick start

Requires Python 3.12 and `make`.

```bash
git clone https://github.com/vminh21/hanoi-aqi-mlops.git
cd hanoi-aqi-mlops

make setup      # create .venv and install dependencies
make ingest     # download 2022-08 → yesterday into data/daily_raw.parquet (~1,600 days)
make train      # train, log to MLflow, register model "hanoi-pm25"
make predict    # forecast the day after the last complete day (normally today)
make report     # redraw images/test_forecast.png
make test
make mlflow-ui  # browse runs at http://127.0.0.1:5000
```

Example output of `make predict`:

```
2026-12-07: PM2.5 ≈ 24.7 µg/m³ (Moderate) → data/predictions/2026-12-07.parquet
```

Backfill a forecast for a past day: `.venv/bin/python -m aqi.predict --run-date 2026-11-30`

## Project structure

```
hanoi-aqi-mlops/
├── src/aqi/
│   ├── config.py     # location, paths, MLflow names
│   ├── ingest.py     # Open-Meteo → daily table, retries on rate limits and timeouts
│   ├── features.py   # leakage-safe feature engineering
│   ├── train.py      # time split, baseline comparison, MLflow logging + registry
│   ├── predict.py    # batch prediction with the registered model
│   └── report.py     # forecast-vs-actual chart for this README
├── tests/            # leakage, lag alignment, AQI category
├── images/
├── Makefile
└── pyproject.toml
```

Generated files (`data/`, `mlflow.db`, `mlruns/`) are git-ignored.

## Design decisions

- **No leakage by construction.** Each feature for day *t* uses only day *t* or earlier. A unit test changes the target day's value and checks that no feature changes.
- **Calendar-aware lags.** The daily table is reindexed to a full calendar before any shift. A missing day therefore becomes a gap; it never silently turns `lag_1` into "two days ago".
- **Archive first.** The weather archive reaches yesterday, so the daily job does not depend on the forecast API, which has its own daily quota.
- **Reference data saved at training time.** Each run logs its training features to MLflow (`reference.parquet`) so drift monitoring can compare against them.

## Roadmap

Each step follows one module of the MLOps Zoomcamp.

- [x] **Problem framing:** baseline and first model
- [x] **Experiment tracking:** MLflow tracking and model registry
- [ ] **Tuning:** hyperparameter search with Optuna, and promoting the best run with an `@champion` alias
- [ ] **Orchestration:** a Prefect flow that runs `ingest → predict` daily and `retrain` weekly, with task retries
- [ ] **Deployment:** a Docker image for the batch job, plus an optional FastAPI `/forecast` endpoint
- [ ] **Monitoring:** an Evidently drift report against the reference data, forecast-vs-actual MAE once each day is observed, metrics stored in Postgres, a Grafana dashboard, and automatic retraining when a threshold is crossed
- [ ] **Best practices:** ruff with pre-commit, an integration test, GitHub Actions CI, and Terraform for cloud storage
- [ ] **Stretch:** OpenAQ station data, multiple districts, and weather-forecast features for *t+1*

## Acknowledgements

- [DataTalksClub MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) for the course structure.
- Weather and air-quality data by [Open-Meteo.com](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The air-quality data are based on CAMS products.

## License

Code is released under the [MIT License](LICENSE). Data remain under their providers' terms (see above).
