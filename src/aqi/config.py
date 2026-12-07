"""Project-wide settings."""
import os
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

LATITUDE = 21.0285   # Hoan Kiem, Hanoi
LONGITUDE = 105.8542
TIMEZONE = "Asia/Bangkok"  # UTC+7, same offset as Vietnam

# Open-Meteo has CAMS PM2.5 for Hanoi starting 2022-08-04.
HISTORY_START = "2022-08-04"

ROOT = Path(__file__).resolve().parents[2]
# Where the data and the MLflow store live. Defaults to the repo. GitHub Actions and the hosted
# app set the same fixed AQI_HOME, because MLflow records absolute artifact paths: with one path
# everywhere, a store written by a CI runner can be read anywhere else.
HOME = Path(os.environ.get("AQI_HOME", ROOT))
DATA_DIR = HOME / "data"
RAW_PATH = DATA_DIR / "daily_raw.parquet"
PREDICTIONS_DIR = DATA_DIR / "predictions"
REFERENCE_PATH = DATA_DIR / "reference.parquet"  # training features of the registered model
MONITORING_PATH = DATA_DIR / "monitoring.parquet"  # saved forecasts joined with what happened

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{HOME / 'mlflow.db'}")
ARTIFACT_ROOT = HOME / "mlruns"  # for experiments created from now on
EXPERIMENT_NAME = "hanoi-pm25-next-day"
MODEL_NAME = "hanoi-pm25"

# A day counts only if most hours have a value.
MIN_HOURS_PER_DAY = 18


def today() -> date:
    """Today's date in Hanoi, regardless of the machine's timezone (Docker/CI run in UTC)."""
    return datetime.now(ZoneInfo(TIMEZONE)).date()
