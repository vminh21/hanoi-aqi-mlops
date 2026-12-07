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
from aqi.predict import resolve_version  # noqa: E402
from aqi.train import evaluation_model_uri, model_input, time_split  # noqa: E402


def test_window(model_uri: str | None = None, valid_days: int = 180,
                test_days: int = 180) -> pd.DataFrame:
    """Actual, model and baseline PM2.5 for each forecast day in the test window."""
    feats = make_features(pd.read_parquet(config.RAW_PATH))
    _, _, test = time_split(feats, valid_days, test_days)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    # Score the production version's holdout model: the refit has already seen this window.
    model = mlflow.pyfunc.load_model(model_uri or evaluation_model_uri(resolve_version("latest")))
    return pd.DataFrame({
        "actual": test[TARGET].to_numpy(),
        "model": model.predict(model_input(model, test[feature_columns(feats)])),
        "baseline": test["pm25_today"].to_numpy(),
    }, index=test.index + pd.Timedelta(days=1)).rename_axis("target_date")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valid-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=180)
    parser.add_argument("--out", default=str(config.ROOT / "images" / "test_forecast.png"))
    args = parser.parse_args()

    # Indexed by the day being forecast (t+1), not the day the features come from.
    df = test_window(valid_days=args.valid_days, test_days=args.test_days)
    x = df.index
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(x, df["actual"], color="#222222", lw=1.6, label="Actual")
    ax.plot(x, df["model"], color="#d9480f", lw=1.6, label="Model forecast")
    ax.plot(x, df["baseline"], color="#868e96", lw=1, ls="--", label='Baseline ("tomorrow = today")')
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
