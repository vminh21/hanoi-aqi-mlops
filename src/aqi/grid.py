"""Daily mean PM2.5 on a 7×7 grid around Hanoi, for the 3D map in the UI.

CAMS data underneath is ~0.4° (~45 km), so the grid steps by 0.4° and covers
the Red River Delta, not individual districts. Finer sampling would only show
interpolation.

    python -m aqi.grid    # writes data/grid.parquet (last 7 complete days)
"""
from __future__ import annotations

import argparse
from datetime import timedelta

import numpy as np
import pandas as pd

from aqi import config
from aqi.ingest import AIR_URL, _get

STEP_DEG = 0.4
HALF_SIZE = 3  # 7×7 cells; every location counts toward the free API quota
GRID_PATH = config.DATA_DIR / "grid.parquet"


def grid_points() -> list[tuple[float, float]]:
    offsets = np.arange(-HALF_SIZE, HALF_SIZE + 1) * STEP_DEG
    return [(round(config.LATITUDE + dy, 4), round(config.LONGITUDE + dx, 4))
            for dy in offsets for dx in offsets]


def fetch_grid(days: int = 7) -> pd.DataFrame:
    end = config.today() - timedelta(days=1)
    start = end - timedelta(days=days - 1)
    pts = grid_points()
    js = _get(AIR_URL, {
        # Overrides the single Hanoi point that _get adds by default.
        "latitude": ",".join(str(lat) for lat, _ in pts),
        "longitude": ",".join(str(lon) for _, lon in pts),
        "hourly": "pm2_5",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    })
    frames = []
    for (lat, lon), loc in zip(pts, js):
        hourly = pd.DataFrame(loc["hourly"])
        hourly["date"] = pd.to_datetime(hourly["time"]).dt.normalize()
        daily = hourly.groupby("date")["pm2_5"].agg(["mean", "count"])
        daily = daily[daily["count"] >= config.MIN_HOURS_PER_DAY]
        frames.append(pd.DataFrame({"lat": lat, "lon": lon, "date": daily.index,
                                    "pm25": daily["mean"].to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    df = fetch_grid(args.days)
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(GRID_PATH)
    print(f"Saved {df[['lat', 'lon']].drop_duplicates().shape[0]} cells × "
          f"{df['date'].nunique()} days to {GRID_PATH}")


if __name__ == "__main__":
    main()
