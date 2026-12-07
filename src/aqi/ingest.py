"""Download hourly PM2.5 and daily weather from Open-Meteo, aggregate to daily."""
from __future__ import annotations

import argparse
import time
from datetime import date, timedelta

import pandas as pd
import requests

from aqi import config
from aqi.features import missing_inputs

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

WEATHER_VARS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
]
# Weather *forecast* for day t+1, as issued ~24 h before each hour (Open-Meteo Previous Runs API).
# Every value is published before 07:00 on t+1, when the daily flow runs, so it is not leakage,
# and training and serving read the very same series (no train/serve skew).
# hourly variable -> (daily column stored on row t, daily aggregation)
NEXT_DAY_FORECAST = {
    "temperature_2m_previous_day1": ("fc_temp_next", "mean"),
    "relative_humidity_2m_previous_day1": ("fc_rh_next", "mean"),
    "precipitation_previous_day1": ("fc_precip_next", "sum"),
    "wind_speed_10m_previous_day1": ("fc_wind_next", "max"),
}
# The archive starts on 2024-01-19 for most of these variables; earlier rows stay NaN.
FORECAST_HISTORY_START = date(2024, 1, 19)

# Days re-fetched by the daily update; recent CAMS values can be revised.
RECENT_DAYS = 30


class IncompleteData(RuntimeError):
    """The newest day is not fully published yet; retrying later can help."""


class QuotaExhausted(RuntimeError):
    """Open-Meteo daily quota is used up; retrying before tomorrow is pointless."""


# The archive API covers up to yesterday; the forecast API only fills a gap if archive lags.
ARCHIVE_LAG_DAYS = 1


def _get(url: str, params: dict) -> dict:
    base = {
        "latitude": config.LATITUDE,
        "longitude": config.LONGITUDE,
        "timezone": config.TIMEZONE,
    }
    # Retry transient failures: rate limits on bursts (HTTP 429) and network timeouts.
    attempts = 5
    for attempt in range(attempts):
        last_try = attempt == attempts - 1
        try:
            resp = requests.get(url, params={**base, **params}, timeout=60)
        except (requests.Timeout, requests.ConnectionError):
            if last_try:
                raise
        else:
            if resp.status_code != 429 or last_try:
                break
            if "Daily API request limit" in resp.text:
                raise QuotaExhausted(f"Open-Meteo daily quota exhausted for {url}; retry tomorrow.")
        time.sleep(10 * 2**attempt)
    resp.raise_for_status()
    return resp.json()


def fetch_pm25_daily(start: date, end: date) -> pd.DataFrame:
    js = _get(AIR_URL, {
        "hourly": "pm2_5",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    })
    hourly = pd.DataFrame(js["hourly"])
    hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()
    daily = hourly.groupby("date")["pm2_5"].agg(["mean", "max", "count"])
    daily = daily[daily["count"] >= config.MIN_HOURS_PER_DAY]
    return daily.rename(columns={"mean": "pm25_mean", "max": "pm25_max"}).drop(columns="count")


def fetch_weather_daily(start: date, end: date) -> pd.DataFrame:
    frames = []
    archive_end = min(end, config.today() - timedelta(days=ARCHIVE_LAG_DAYS))
    if start <= archive_end:
        js = _get(ARCHIVE_URL, {
            "daily": ",".join(WEATHER_VARS),
            "start_date": start.isoformat(),
            "end_date": archive_end.isoformat(),
        })
        frames.append(pd.DataFrame(js["daily"]))
    recent_start = max(start, archive_end + timedelta(days=1))
    if recent_start <= end:
        js = _get(FORECAST_URL, {
            "daily": ",".join(WEATHER_VARS),
            "start_date": recent_start.isoformat(),
            "end_date": end.isoformat(),
        })
        frames.append(pd.DataFrame(js["daily"]))
    weather = pd.concat(frames, ignore_index=True)
    weather["date"] = pd.to_datetime(weather["time"])
    return weather.drop(columns="time").set_index("date")


def next_day_forecast_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly forecasts per valid day, then store them on the day *before* (row t holds t+1).

    A day with any missing hour is left NaN rather than aggregated from a partial day.
    """
    hourly = hourly.assign(date=pd.to_datetime(hourly["time"]).dt.normalize())
    out = {}
    for var, (col, how) in NEXT_DAY_FORECAST.items():
        grouped = hourly.groupby("date")[var]
        out[col] = grouped.agg(how).where(grouped.count() == 24)
    daily = pd.DataFrame(out)
    daily.index = daily.index - pd.Timedelta(days=1)
    return daily.rename_axis("date")


def fetch_next_day_forecast(start: date, end: date) -> pd.DataFrame:
    """Forecast features for rows t in [start, end], i.e. valid days start+1 .. end+1."""
    start = max(start, FORECAST_HISTORY_START - timedelta(days=1))
    if start > end:
        return pd.DataFrame(columns=[c for c, _ in NEXT_DAY_FORECAST.values()])
    js = _get(PREVIOUS_RUNS_URL, {
        "hourly": ",".join(NEXT_DAY_FORECAST),
        "start_date": (start + timedelta(days=1)).isoformat(),
        "end_date": (end + timedelta(days=1)).isoformat(),
    })
    return next_day_forecast_from_hourly(pd.DataFrame(js["hourly"]))


def build_daily(start: date, end: date) -> pd.DataFrame:
    """Daily table for [start, end]. Only use days that are fully in the past."""
    pm = fetch_pm25_daily(start, end)
    weather = fetch_weather_daily(start, end)
    fc = fetch_next_day_forecast(start, end)
    # Forecast features are optional: a missing one becomes NaN, never a dropped day.
    return pm.join(weather, how="inner").join(fc, how="left").sort_index()


def add_forecast_history(start: date, end: date) -> int:
    """One-off: add forecast columns to the existing table without re-downloading anything else."""
    daily = pd.read_parquet(config.RAW_PATH)
    fc = fetch_next_day_forecast(start, end)
    daily = daily.drop(columns=[c for c in fc.columns if c in daily]).join(fc, how="left")
    daily.to_parquet(config.RAW_PATH)
    return int(fc.notna().all(axis=1).sum())


def upsert(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Merge new days into the table; on overlap the new values win."""
    kept = existing[~existing.index.isin(new.index)]
    return pd.concat([kept, new]).sort_index()


def update_recent(days: int = RECENT_DAYS) -> pd.DataFrame:
    """Re-fetch the last `days` complete days and upsert them into the local table."""
    if not config.RAW_PATH.exists():
        raise FileNotFoundError(f"{config.RAW_PATH} not found; run a full backfill first (make ingest).")
    end = config.today() - timedelta(days=1)
    new = build_daily(end - timedelta(days=days - 1), end)
    merged = upsert(pd.read_parquet(config.RAW_PATH), new)
    merged.to_parquet(config.RAW_PATH)
    # Save what we have, but flag it if yesterday is not complete yet.
    if missing := missing_inputs(new, pd.Timestamp(end)):
        raise IncompleteData(f"{end} is not complete yet (missing: {', '.join(missing)}).")
    return new


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=config.HISTORY_START)
    # Default stops where the weather archive ends, so a full backfill never needs the forecast API.
    parser.add_argument("--end", default=(config.today() - timedelta(days=ARCHIVE_LAG_DAYS)).isoformat())
    parser.add_argument("--recent", type=int, metavar="DAYS",
                        help="Only re-fetch the last DAYS days and merge them into the existing table.")
    parser.add_argument("--forecast-history", action="store_true",
                        help="Only add the next-day weather forecast columns to the existing table.")
    args = parser.parse_args()

    if args.forecast_history:
        n = add_forecast_history(date.fromisoformat(args.start), date.fromisoformat(args.end))
        print(f"Added next-day forecast features for {n} days to {config.RAW_PATH}")
        return
    if args.recent:
        new = update_recent(args.recent)
        print(f"Updated {len(new)} days ({new.index.min().date()} → {new.index.max().date()}) in {config.RAW_PATH}")
        return

    df = build_daily(date.fromisoformat(args.start), date.fromisoformat(args.end))
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(config.RAW_PATH)
    print(f"Saved {len(df)} days ({df.index.min().date()} → {df.index.max().date()}) to {config.RAW_PATH}")


if __name__ == "__main__":
    main()
