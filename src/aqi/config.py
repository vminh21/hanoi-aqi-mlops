"""Project-wide settings."""
from pathlib import Path

LATITUDE = 21.0285   # Hoan Kiem, Hanoi
LONGITUDE = 105.8542
TIMEZONE = "Asia/Bangkok"  # UTC+7, same offset as Vietnam

# Open-Meteo has CAMS PM2.5 for Hanoi starting 2022-08-04.
HISTORY_START = "2022-08-04"

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "daily_raw.parquet"
PREDICTIONS_DIR = DATA_DIR / "predictions"

MLFLOW_TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
EXPERIMENT_NAME = "hanoi-pm25-next-day"
MODEL_NAME = "hanoi-pm25"

# A day counts only if most hours have a value.
MIN_HOURS_PER_DAY = 18
