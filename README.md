# Hanoi AQI MLOps

**A daily next-day PM2.5 forecast for Hanoi, with a production-style ML pipeline around the model.**

[![CI](https://github.com/vminh21/hanoi-aqi-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/vminh21/hanoi-aqi-mlops/actions/workflows/ci.yml)
[![Pipeline](https://github.com/vminh21/hanoi-aqi-mlops/actions/workflows/pipeline.yml/badge.svg)](https://github.com/vminh21/hanoi-aqi-mlops/actions/workflows/pipeline.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%2B%20registry-0194E2?logo=mlflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikitlearn&logoColor=white)
![Prefect](https://img.shields.io/badge/Prefect-3-070E10?logo=prefect&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hanoi-aqi-mlops-bargqqyarqddwzrxjgmwdk.streamlit.app/)
![License](https://img.shields.io/badge/license-MIT-green)

<p align="center"><b><a href="https://hanoi-aqi-mlops-bargqqyarqddwzrxjgmwdk.streamlit.app/">▶ Live demo</a></b> · updated daily by the pipeline</p>

<p align="center">
  <img src="images/ui_overview.jpg" alt="The Streamlit app: tomorrow's PM2.5 forecast for Hanoi" width="900">
</p>

Every morning a scheduled GitHub Actions workflow downloads yesterday's air-quality and weather data plus tomorrow's weather forecast, predicts today's average PM2.5 for Hanoi, saves the forecast, and checks past forecasts against what actually happened.
Every Monday it retrains the model, and the new one goes to production only if it passes a quality gate.
A Streamlit app shows the forecast, the data, and how the model and the pipeline behave.

## Highlights

- **End-to-end pipeline, not just a notebook:** ingestion → features → training → registry → scheduled batch prediction → app.
- **Honest evaluation:** time-based split, a "tomorrow = today" baseline that the model must beat, and a unit test that checks no feature leaks the future.
- **Safe retraining:** a quality gate registers a new model in MLflow only if it beats both the baseline and the current model on the same test window. A rejected run keeps its reason as an MLflow tag.
- **Runs by itself:** GitHub Actions runs the Prefect flows on schedule and keeps the data and MLflow store on a `state` branch, which the [hosted Streamlit demo](https://hanoi-aqi-mlops-bargqqyarqddwzrxjgmwdk.streamlit.app/) reads.
- **Production habits:** Prefect flows in Hanoi time, idempotent upserts, retries that skip an exhausted API quota, and runs that fail loudly when data is incomplete.
- **Explainable to non-experts:** an app where anyone can try a forecast for any past day, see which inputs mattered, and play "beat the model".

## Contents

[Why](#why) · [How it works](#how-it-works) · [Results](#results) · [Data](#data) · [Quick start](#quick-start) · [App](#app) · [Project structure](#project-structure) · [Design decisions](#design-decisions) · [Tech stack](#tech-stack) · [Roadmap](#roadmap)

## Why

Hanoi regularly ranks among the most polluted cities in Southeast Asia, especially in the dry season from November to March.
A reliable next-day PM2.5 forecast lets people plan ahead: wear a mask, keep children indoors, or move outdoor activities.

This is my capstone project for [MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp).
The goal is less about the best possible model and more about the lifecycle around it: ingestion, experiment tracking, model registry, scheduled batch prediction, monitoring, and retraining.

## How it works

**Every day at 07:00 (`daily-forecast` flow)**

1. **Update data.** Re-download the last 30 days of hourly PM2.5 and daily weather from Open-Meteo, turn them into one row per day, and upsert them into `data/daily_raw.parquet`.
2. **Check.** Stop with a clear error if yesterday's PM2.5 or weather is missing. Prefect retries twice, 10 minutes apart, in case the data is published late.
3. **Forecast.** Build yesterday's features and predict today's mean PM2.5 with the latest registered model.
4. **Save.** Write the forecast, its inputs and the exact model version to `data/predictions/<date>.parquet`, so it can be compared with the real value the next day.
5. **Monitor.** Join every past forecast with what actually happened, compute the 7- and 30-day MAE of the model and of the baseline, and log a warning if the model did worse than the baseline over the last 7 days (`data/monitoring.parquet`).

**Every Monday at 06:00 (`weekly-retrain` flow)**

1. Update the data the same way.
2. Train a new model, log the run to MLflow, and score it on the latest 180 days.
3. If it passes the quality gate, refit the same model on **all** days up to yesterday and register that as a new version of `hanoi-pm25`. Otherwise keep the current model.

```mermaid
flowchart LR
    A[Open-Meteo<br/>Air Quality API] --> C[ingest.py<br/>hourly → daily, upsert]
    B[Open-Meteo<br/>Weather Archive] --> C
    C --> D[(daily_raw.parquet)]
    D --> E[features.py<br/>lags, rolling means,<br/>weather, calendar]
    E --> F[train.py<br/>quality gate]
    F --> G[(MLflow<br/>tracking + registry)]
    G --> H[predict.py]
    E --> H
    H --> I[(predictions)]
    I -.-> J[Evidently + Grafana<br/>monitoring]
    J -.-> F

    subgraph P[Prefect]
        direction TB
        P1[daily-forecast<br/>every day 07:00 ICT]
        P2[weekly-retrain<br/>Monday 06:00 ICT]
    end
    P1 -.-> C
    P1 -.-> H
    P2 -.-> C
    P2 -.-> F

    classDef planned stroke-dasharray: 5 5,color:#888
    class J planned
```

<sub>Monitoring (Evidently + Grafana) is planned; see [Roadmap](#roadmap).</sub>

| | |
|---|---|
| **Target** | Mean PM2.5 (µg/m³) of day *t+1*, mapped to a [US EPA AQI category](https://www.airnow.gov/aqi/aqi-basics/) |
| **Features** | Only data known at the end of day *t*: today's PM2.5 mean and max, lags (1, 2, 3, 7 days), rolling means (3, 7, 14 days), daily weather (temperature, humidity, rain, wind speed and direction), the **weather forecast for *t+1*** issued a day ahead (temperature, humidity, rain, max wind), and the season and weekday of *t+1* |
| **Model** | `HistGradientBoostingRegressor` (scikit-learn) |
| **Validation** | Time-based split: the last 180 days are the test set and the 180 days before them are validation. Nothing is shuffled. |
| **Baseline** | "Tomorrow = today". PM2.5 is highly persistent, so a model has to beat this to be worth deploying. |
| **Orchestration** | Prefect: a daily forecast at 07:00 and a weekly retrain on Monday at 06:00 (Asia/Ho_Chi_Minh) |

## Results

![Model forecast vs actual PM2.5 on the test period](images/test_forecast.png)

| Split | Model MAE (µg/m³) | Baseline MAE | MAE reduction |
|---|---|---|---|
| Validation | **10.26** | 14.36 | 29% |
| Test | **8.76** | 11.67 | 25% |

<sub>As of 2026-12-08. Scores come from the holdout model (trained up to 2025-12-11), so the test window is unseen. The production model is the same recipe refit on every day up to 2026-12-06: cloud registry v1 in the live demo (local registry v5 during development, same scores). Every retrain refreshes these numbers.</sub>

**What moved the needle:** adding the weather *forecast* for day *t+1*. Without it (v3/v4) the test MAE was 10.92, only 6% better than the baseline, because today's data says little about a front arriving tomorrow. With it, test MAE dropped to 8.76.
Permutation importance confirms why: tomorrow's forecast maximum wind is the second most important feature, after today's PM2.5 peak, since wind is what disperses pollution.
The forecast values come from the Open-Meteo Previous Runs API, i.e. what the weather model predicted about 24 hours in advance, so the model only uses information that was really available at 07:00. They correlate 0.77 with the weather that actually happened (not 1.0).
The chart shows the model still under-shoots the sharpest spikes.

> **Caveat:** the target is CAMS *modelled* PM2.5, which is itself driven by weather-model meteorology, so a weather-forecast feature is expected to help a lot here. On ground-station measurements (OpenAQ, on the roadmap) the gain may well be smaller.

## Data

| Source | Variables | Coverage |
|---|---|---|
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | Hourly PM2.5 | 2022-08-04 → now |
| [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) | Daily temperature, humidity, precipitation, wind | Up to yesterday |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | Hourly weather forecast issued ~24 h ahead, aggregated per day | 2024-01-19 → tomorrow (earlier rows are left empty; the model handles missing values) |

All three APIs are free and need no API key. A day is kept only if at least 18 of its 24 hourly PM2.5 values are present.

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
make ingest     # one-off backfill: 2022-08 → yesterday into data/daily_raw.parquet (~1,600 days)
make train      # train, log to MLflow, register "hanoi-pm25" if it passes the quality gate
make predict    # forecast the day after the last complete day (normally today)
make test
```

| Command | What it does |
|---|---|
| `make update` | Re-fetch the last 30 days and upsert them into the local table |
| `make daily` | Run the Prefect `daily-forecast` flow once (`update` → `predict`) |
| `make retrain` | Run the Prefect `weekly-retrain` flow once (`update` → `train` → gate) |
| `make serve` | Keep running and trigger both flows on schedule (Ctrl+C to stop) |
| `make monitor` | Score saved forecasts against actuals and print the 7-day MAE |
| `make report` | Redraw `images/test_forecast.png` |
| `make ui` | Open the interactive app at http://localhost:8501 (see [App](#app)) |
| `make grid` | Fetch 7 days of PM2.5 on a 7×7 grid for the app's 3D map |
| `make mlflow-ui` | Browse runs and model versions at http://127.0.0.1:5001 (5000 is often taken by AirPlay on macOS) |

Example output of `make daily`:

```
Task run 'update_data' - Upserted 30 days (2026-11-07 → 2026-12-06)
Task run 'forecast'    - 2026-12-07: PM2.5 ≈ 24.7 µg/m³ (Moderate) → 2026-12-07.parquet
Flow run 'daily-forecast' - Finished in state Completed()
```

`make serve` starts a temporary Prefect server that lives only while the process runs.
To keep run history and use the Prefect UI, start `prefect server start` in another terminal and set `PREFECT_API_URL=http://127.0.0.1:4200/api` before running `make serve`.

### Running with Docker

One image runs both the pipeline and the app. State is kept in `docker-state/` on the host.

```bash
docker compose build
docker compose run --rm pipeline bootstrap   # once: full history, first model, first forecast
docker compose up -d                         # Prefect scheduler + app at http://localhost:8501
docker compose run --rm pipeline daily       # run one flow by hand (daily | retrain)
```

### Running on GitHub Actions

The [`pipeline`](.github/workflows/pipeline.yml) workflow is the production scheduler, so no laptop has to stay on:

| When (Hanoi time) | Job |
|---|---|
| Every day ~07:17 | `daily-forecast` flow (update → forecast → monitor) |
| Every day ~09:17 | Second try, skipped if today's forecast already exists |
| Monday ~06:17 | `weekly-retrain` flow (update → train → gate → refit) |
| Manual | `bootstrap`: full history backfill, first model, first forecast (`python -m aqi.flows bootstrap`) |

Runners are temporary, so the state (daily table, forecasts, monitoring report, MLflow store) lives on the [`state`](../../tree/state) branch. The workflow keeps that store at a fixed path (`AQI_HOME=/tmp/hanoi-aqi`), because MLflow records absolute artifact paths: the same path everywhere lets any machine read a store written by a runner. Each run restores it with [`scripts/state.sh`](scripts/state.sh), runs the flow, and force-pushes the result as a single snapshot commit by `github-actions[bot]`, so the branch never grows. Code stays on `main`.
The cloud registry is separate from a local one, so version numbers differ. Use either the workflow or `make serve`, not both, against the same data.

Backfill a forecast for a past day: `.venv/bin/python -m aqi.predict --run-date 2026-11-30`

## App

`make ui` starts a Streamlit app (in Vietnamese) for exploring and testing the project. A hosted copy runs at **[hanoi-aqi-mlops-bargqqyarqddwzrxjgmwdk.streamlit.app](https://hanoi-aqi-mlops-bargqqyarqddwzrxjgmwdk.streamlit.app/)**.

![App overview](images/ui_overview.jpg)

| Page | What you can do |
|---|---|
| Tổng quan | Latest saved forecast, key numbers, and what the pipeline does each day |
| Dữ liệu | 3D map of PM2.5 over the Red River Delta, the daily series with AQI bands, and weather vs PM2.5 |
| Thử dự báo | Forecast any past day in memory and compare model, baseline and actual; warns when the day was in the training set |
| Thử thách | Guess tomorrow's PM2.5 yourself and try to beat the model (XP and streaks) |
| Model | Registry versions with gate reasons, every model on the current test window, permutation importance, saved forecasts vs actuals |
| Pipeline | Run the same commands Prefect runs, with their output |

<p align="center">
  <img src="images/ui_map.jpg" alt="3D map of daily PM2.5 over the Red River Delta" width="900">
  <br><sub>Dữ liệu page: each column is one ~45 km CAMS grid cell. Height and colour show daily mean PM2.5.</sub>
</p>

On the server side, opening a page only reads local files (`data/`, `mlflow.db`); the Open-Meteo API is called only from the Pipeline page buttons. The browser loads the Nunito font from Google Fonts and the map tiles from CARTO.
**Hosted demo.** Without local data, the app switches to demo mode (`app/demo_state.py`): it downloads the state that the GitHub Actions pipeline publishes on the `state` branch, refreshes it at most once an hour, and replaces the Pipeline buttons with the run schedule. This is how it runs on Streamlit Community Cloud with `requirements.txt`; nothing has to be uploaded by hand. If the repository is private, add a read-only GitHub token as the Streamlit secret `AQI_STATE_TOKEN` (fine-grained, *Contents: read* on this repo only).

"Bụi", the mascot, and the skyline are drawn in SVG by `app/ui_style.py`. To use your own picture behind the haze, put `app/assets/hero.jpg` (an image you have the rights to).

## Project structure

```
hanoi-aqi-mlops/
├── src/aqi/
│   ├── config.py     # location, paths, MLflow names
│   ├── ingest.py     # Open-Meteo → daily table, retries on rate limits and timeouts
│   ├── features.py   # leakage-safe feature engineering
│   ├── train.py      # time split, baseline comparison, quality gate, MLflow registry
│   ├── predict.py    # batch prediction with the registered model
│   ├── flows.py      # Prefect flows: daily forecast, weekly retrain, schedules
│   ├── monitor.py    # forecast vs actual, rolling MAE, alert when worse than baseline
│   ├── grid.py       # 7×7 PM2.5 grid for the 3D map
│   └── report.py     # forecast-vs-actual chart for this README
├── app/              # Streamlit UI (streamlit_app.py), visual layer (ui_style.py), hosted demo loader (demo_state.py)
├── tests/            # leakage, lag alignment, upsert, gate and refit, monitoring
├── scripts/state.sh  # restore/save pipeline state on the `state` branch
├── .github/workflows # ci.yml (lint + tests), pipeline.yml (scheduled runs)
├── images/
├── Dockerfile, docker-compose.yml
├── Makefile
└── pyproject.toml
```

Generated files (`data/`, `mlflow.db`, `mlruns/`) are git-ignored.

## Design decisions

- **No leakage by construction.** Each feature for day *t* uses only day *t* or earlier. A unit test changes the target day's value and checks that no feature changes.
- **Calendar-aware lags.** The daily table is reindexed to a full calendar before any shift. A missing day therefore becomes a gap; it never silently turns `lag_1` into "two days ago".
- **Archive first.** The weather archive reaches yesterday, so the daily job does not depend on the forecast API, which has its own daily quota.
- **Evaluate on a holdout, then refit for production.** Each run first trains a *holdout model* that never sees the last 360 days and scores it there. If the gate passes, the same recipe is refit on every labelled day and that refit is registered, so production knows the latest weeks. The holdout model stays logged with the run (`holdout_model_uri` tag), and every later comparison, chart and what-if in the app uses it, never the refit.
- **Quality gate before registering.** A candidate must beat the baseline on the latest test window. It is then compared with the current version's holdout model on the same window:
  - **same recipe** (same hyperparameters and features, i.e. the weekly retrain): it may be at most 0.3 µg/m³ worse, so the model is refreshed every week instead of being kept stale by a near coin-flip comparison;
  - **new recipe** (new features or tuning): it must be strictly better.
  The decision and the rule used are logged as the MLflow tag `gate_reason`.
- **Incremental, idempotent updates.** The daily flow re-fetches only the last 30 days (recent CAMS values can be revised) and upserts them, so running it twice changes nothing. A full history download happens only once.
- **Hanoi time everywhere.** "Today" is computed in `Asia/Ho_Chi_Minh` instead of the machine's clock, and the schedules use the same timezone, so the job behaves the same on a laptop, in Docker, or in UTC-based CI.
- **Retries that know when to stop.** HTTP calls retry rate limits and timeouts. Prefect retries the update task twice, 10 minutes apart, after a longer outage or when yesterday's data is not fully published yet. An exhausted daily API quota is never retried.
- **No silent gaps.** A forecast needs yesterday's PM2.5 *and* weather. If either is missing, the run fails loudly instead of letting the model impute it. The next-day weather forecast is the one exception: it is optional, and a missing value is passed to the model as missing.
- **Same forecast series for training and serving.** Training uses forecasts issued ~24 h ahead, and the daily run reads the very same series for today instead of the fresher same-morning forecast, so the model is never fed inputs that are more accurate than the ones it learned from.
- **Reference data saved at training time.** A registered run logs the data its production model was fit on (`reference.parquet`) and refreshes the local copy, so drift monitoring always compares against the model in production.

## Tech stack

| Area | Tools |
|---|---|
| Data | Open-Meteo APIs, `requests`, pandas, Parquet |
| Model | scikit-learn `HistGradientBoostingRegressor` |
| Experiment tracking & registry | MLflow (SQLite backend) |
| Orchestration | Prefect 3 (flows, retries), GitHub Actions (schedule, state branch) |
| App | Streamlit, Altair, pydeck |
| Packaging | Docker, Docker Compose |
| Quality | pytest, pyflakes, GitHub Actions CI, Makefile |

## Roadmap

Each step follows one module of the MLOps Zoomcamp.

- [x] **Problem framing:** baseline and first model
- [x] **Experiment tracking:** MLflow tracking and model registry
- [ ] **Tuning:** hyperparameter search with Optuna, and promoting the best run with an `@champion` alias
- [x] **Orchestration:** Prefect flows for the daily `update → predict → monitor` and the weekly `update → retrain → gate`, run on schedule by GitHub Actions
- [x] **Deployment:** a Docker image and compose file for the scheduler and the app, and scheduled runs on GitHub Actions
- [ ] **Serving API:** an optional FastAPI `/forecast` endpoint
- [x] **Monitoring (basic):** forecast-vs-actual MAE every day, compared with the baseline, with an alert in the flow log and the app
- [ ] **Monitoring (full):** an Evidently drift report against the reference data, metrics in Postgres, a Grafana dashboard, and automatic retraining when the alert fires
- [ ] **Best practices:** ruff with pre-commit, an integration test, GitHub Actions CI, and Terraform for cloud storage
- [x] **Fresher production model:** once the gate passes, refit on all data, so production is at most a week old
- [x] **Weather-forecast features for *t+1*:** test MAE 10.92 → 8.76
- [ ] **Stretch:** OpenAQ station data and multiple districts

## Acknowledgements

- [DataTalksClub MLOps Zoomcamp](https://github.com/DataTalksClub/mlops-zoomcamp) for the course structure.
- Weather and air-quality data by [Open-Meteo.com](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The air-quality data are based on CAMS products.
- Basemap © [CARTO](https://carto.com/attributions), © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors.

## License

Code is released under the [MIT License](LICENSE). Data remain under their providers' terms (see above).
