"""Monitoring: compare every saved production forecast with what actually happened.

Writes data/monitoring.parquet, one row per forecast day, with the model error, the
"tomorrow = today" baseline error, and rolling MAE over the last 7 and 30 observed days.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from aqi import config


@dataclass
class Health:
    observed_days: int
    mae_7: float | None
    baseline_mae_7: float | None
    alert: bool  # the model did worse than the baseline over the last 7 observed days

    def summary(self) -> str:
        if self.mae_7 is None:
            return f"{self.observed_days} forecast(s) checked against actuals; not enough for a 7-day MAE yet."
        return (f"7-day MAE {self.mae_7:.2f} vs baseline {self.baseline_mae_7:.2f} "
                f"over {self.observed_days} observed day(s)" + (" — ALERT: worse than baseline" if self.alert else ""))


def load_predictions(predictions_dir: Path) -> pd.DataFrame:
    files = sorted(predictions_dir.glob("*.parquet")) if predictions_dir.exists() else []
    if not files:
        return pd.DataFrame(columns=["target_date", "pm25_pred", "pm25_today", "model_uri"])
    return pd.concat([pd.read_parquet(f, columns=["target_date", "pm25_pred", "pm25_today", "model_uri"])
                      for f in files], ignore_index=True)


def forecast_vs_actual(daily: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """One row per forecast day: forecast, baseline, actual (NaN until observed), errors, rolling MAE."""
    out = (preds.assign(target_date=pd.to_datetime(preds["target_date"]))
                .drop_duplicates("target_date", keep="last")
                .set_index("target_date").sort_index()
                .rename(columns={"pm25_pred": "forecast", "pm25_today": "baseline"}))
    out["actual"] = daily["pm25_mean"].reindex(out.index)
    out["abs_error"] = (out["forecast"] - out["actual"]).abs()
    out["baseline_abs_error"] = (out["baseline"] - out["actual"]).abs()
    observed = out["actual"].notna()
    for win in (7, 30):
        # Rolling over observed forecasts only, so a missing actual does not shrink the window.
        out[f"mae_{win}"] = out.loc[observed, "abs_error"].rolling(win, min_periods=win).mean()
        out[f"baseline_mae_{win}"] = out.loc[observed, "baseline_abs_error"].rolling(win, min_periods=win).mean()
    return out


def health(report: pd.DataFrame) -> Health:
    observed = report.dropna(subset=["actual"])
    if observed.empty or pd.isna(observed["mae_7"].iloc[-1]):
        return Health(len(observed), None, None, False)
    mae, base = float(observed["mae_7"].iloc[-1]), float(observed["baseline_mae_7"].iloc[-1])
    return Health(len(observed), mae, base, mae > base)


def run() -> Health:
    report = forecast_vs_actual(pd.read_parquet(config.RAW_PATH), load_predictions(config.PREDICTIONS_DIR))
    config.MONITORING_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_parquet(config.MONITORING_PATH)
    return health(report)


if __name__ == "__main__":
    print(run().summary())
