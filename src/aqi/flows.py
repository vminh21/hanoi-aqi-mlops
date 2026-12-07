"""Prefect flows: a daily forecast and a weekly retrain.

    python -m aqi.flows daily      # run the daily flow once
    python -m aqi.flows retrain    # run the weekly flow once
    python -m aqi.flows serve      # keep running and trigger both on schedule
    python -m aqi.flows bootstrap  # first run on an empty store: full history, first model, first forecast
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

import pandas as pd
from prefect import flow, get_run_logger, serve, task
from prefect.schedules import Cron

from aqi import config, monitor
from aqi.ingest import RECENT_DAYS, QuotaExhausted, build_daily, update_recent
from aqi.predict import Forecast, predict_for
from aqi.train import TrainResult, train_model

SCHEDULE_TZ = "Asia/Ho_Chi_Minh"


def _retry_unless_quota(task, task_run, state) -> bool:
    """Retry transient failures, but not an exhausted daily API quota."""
    try:
        state.result()
    except QuotaExhausted:
        return False
    except Exception:
        return True
    return False


# ingest._get already retries quick blips; this covers longer outages.
@task(retries=2, retry_delay_seconds=600, retry_condition_fn=_retry_unless_quota)
def update_data(days: int = RECENT_DAYS) -> int:
    logger = get_run_logger()
    new = update_recent(days)
    logger.info("Upserted %d days (%s → %s)", len(new),
                new.index.min().date(), new.index.max().date())
    return len(new)


@task
def forecast(run_date: date) -> Forecast:
    logger = get_run_logger()
    fc = predict_for(run_date)
    logger.info("%s: PM2.5 ≈ %.1f µg/m³ (%s) → %s",
                fc.target_date, fc.pm25, fc.category, fc.path.name)
    return fc


@task(retries=2, retry_delay_seconds=600, retry_condition_fn=_retry_unless_quota)
def backfill() -> int:
    """Download the full history once. Later runs only re-fetch recent days."""
    logger = get_run_logger()
    daily = build_daily(date.fromisoformat(config.HISTORY_START), config.today() - timedelta(days=1))
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(config.RAW_PATH)
    logger.info("Saved %d days (%s → %s)", len(daily), daily.index.min().date(), daily.index.max().date())
    return len(daily)


@task
def check_forecasts() -> monitor.Health:
    """Score every saved forecast whose day has passed; warn if the model trails the baseline."""
    logger = get_run_logger()
    health = monitor.run()
    (logger.warning if health.alert else logger.info)(health.summary())
    return health


@task
def retrain() -> TrainResult:
    logger = get_run_logger()
    result = train_model(pd.read_parquet(config.RAW_PATH))
    if result.registered_version:
        logger.info("Registered %s v%s: %s", config.MODEL_NAME, result.registered_version, result.reason)
    else:
        logger.warning("Kept the current model: %s", result.reason)
    return result


@flow(name="daily-forecast", log_prints=True)
def daily_forecast(run_date: str | None = None) -> Forecast:
    """Refresh the last few weeks of data, then forecast the day after run_date (default: yesterday)."""
    day = date.fromisoformat(run_date) if run_date else config.today() - timedelta(days=1)
    update_data()
    fc = forecast(day)
    check_forecasts()
    return fc


@flow(name="bootstrap", log_prints=True)
def bootstrap() -> Forecast:
    """Set up an empty store: full history, first registered model, first forecast."""
    backfill()
    retrain()
    fc = forecast(config.today() - timedelta(days=1))
    check_forecasts()
    return fc


@flow(name="weekly-retrain", log_prints=True)
def weekly_retrain() -> TrainResult:
    """Refresh data, retrain, and register the new model only if it passes the quality gate."""
    update_data()
    return retrain()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["daily", "retrain", "serve", "bootstrap"])
    parser.add_argument("--run-date", help="daily only: last complete day (default: yesterday)")
    args = parser.parse_args()

    if args.command == "daily":
        daily_forecast(args.run_date)
    elif args.command == "retrain":
        weekly_retrain()
    elif args.command == "bootstrap":
        bootstrap()
    else:
        serve(
            # 07:00 in Hanoi, so the forecast is ready for the morning. If yesterday's data is
            # not published yet, update_data raises IncompleteData and retries twice, 10 min apart.
            daily_forecast.to_deployment(name="daily", schedule=Cron("0 7 * * *", timezone=SCHEDULE_TZ)),
            # Monday 06:00, before that day's forecast.
            weekly_retrain.to_deployment(name="weekly", schedule=Cron("0 6 * * 1", timezone=SCHEDULE_TZ)),
        )


if __name__ == "__main__":
    main()
