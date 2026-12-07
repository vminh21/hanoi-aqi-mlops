"""Download hourly PM2.5 and daily weather from Open-Meteo, aggregate to daily."""
from __future__ import annotations

import argparse
import time
from datetime import date, timedelta

import pandas as pd
import requests

from aqi import config

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_VARS = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
]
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
                raise RuntimeError(f"Open-Meteo daily quota exhausted for {url}; retry tomorrow.")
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
    archive_end = min(end, date.today() - timedelta(days=ARCHIVE_LAG_DAYS))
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


def build_daily(start: date, end: date) -> pd.DataFrame:
    """Daily table for [start, end]. Only use days that are fully in the past."""
    pm = fetch_pm25_daily(start, end)
    weather = fetch_weather_daily(start, end)
    return pm.join(weather, how="inner").sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=config.HISTORY_START)
    # Default stops where the weather archive ends, so a full backfill never needs the forecast API.
    parser.add_argument("--end", default=(date.today() - timedelta(days=ARCHIVE_LAG_DAYS)).isoformat())
    args = parser.parse_args()

    df = build_daily(date.fromisoformat(args.start), date.fromisoformat(args.end))
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(config.RAW_PATH)
    print(f"Saved {len(df)} days ({df.index.min().date()} → {df.index.max().date()}) to {config.RAW_PATH}")


if __name__ == "__main__":
    main()
