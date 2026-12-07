"""Plot the registered model against actual PM2.5 on the test period (for the README)."""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from aqi import config  # noqa: E402
from aqi.features import TARGET, feature_columns, make_features  # noqa: E402
from aqi.train import time_split  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valid-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=180)
    parser.add_argument("--out", default=str(config.ROOT / "images" / "test_forecast.png"))
    args = parser.parse_args()

    feats = make_features(pd.read_parquet(config.RAW_PATH))
    _, _, test = time_split(feats, args.valid_days, args.test_days)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/latest")
    pred = model.predict(test[feature_columns(feats)])

    # Plot against the day being forecast (t+1), not the day the features come from.
    x = test.index + pd.Timedelta(days=1)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x, test[TARGET], color="#222222", lw=1.6, label="Actual")
    ax.plot(x, pred, color="#d9480f", lw=1.6, label="Model forecast")
    ax.plot(x, test["pm25_today"], color="#868e96", lw=1, ls="--", label='Baseline ("tomorrow = today")')
    ax.axhline(35.4, color="#868e96", lw=0.8, ls=":")
    ax.annotate("35.4: unhealthy for\nsensitive groups (US EPA)", xy=(1.005, 35.4),
                xycoords=("axes fraction", "data"), va="center", fontsize=8, color="#495057")
    ax.set_ylabel("Daily mean PM2.5 (µg/m³)")
    ax.set_title("Hanoi next-day PM2.5: test period", loc="left", pad=28)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.tight_layout()

    config.ROOT.joinpath("images").mkdir(exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
