"""Train next-day PM2.5 model with a time-based split, log everything to MLflow."""
from __future__ import annotations

import argparse

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from aqi import config
from aqi.features import TARGET, feature_columns, make_features


def time_split(feats: pd.DataFrame, valid_days: int, test_days: int):
    data = feats.dropna(subset=[TARGET, "pm25_today"])
    test = data.iloc[-test_days:]
    valid = data.iloc[-(test_days + valid_days):-test_days]
    train = data.iloc[:-(test_days + valid_days)]
    return train, valid, test


def evaluate(y_true, y_pred) -> dict:
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valid-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=180)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=4)
    args = parser.parse_args()

    daily = pd.read_parquet(config.RAW_PATH)
    feats = make_features(daily)
    train, valid, test = time_split(feats, args.valid_days, args.test_days)
    cols = feature_columns(feats)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    params = {
        "learning_rate": args.learning_rate,
        "max_iter": args.max_iter,
        "max_depth": args.max_depth,
    }
    with mlflow.start_run() as run:
        mlflow.log_params({**params,
                           "train_start": str(train.index.min().date()),
                           "train_end": str(train.index.max().date()),
                           "test_end": str(test.index.max().date()),
                           "n_train": len(train)})

        model = HistGradientBoostingRegressor(random_state=42, **params)
        model.fit(train[cols], train[TARGET])

        for name, part in [("valid", valid), ("test", test)]:
            model_m = evaluate(part[TARGET], model.predict(part[cols]))
            # Naive baseline: tomorrow = today.
            base_m = evaluate(part[TARGET], part["pm25_today"])
            mlflow.log_metrics({f"{name}_{k}": v for k, v in model_m.items()})
            mlflow.log_metrics({f"{name}_baseline_{k}": v for k, v in base_m.items()})
            print(f"{name:5s}  model MAE={model_m['mae']:.2f}  baseline MAE={base_m['mae']:.2f}")

        # Keep the training features as reference data for drift monitoring later.
        ref_path = config.DATA_DIR / "reference.parquet"
        train.to_parquet(ref_path)
        mlflow.log_artifact(str(ref_path))

        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(train[cols], model.predict(train[cols])),
            registered_model_name=config.MODEL_NAME,
            # We trained this model ourselves, so trust only the one type skops flags for it.
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            ],
        )
        print(f"Run {run.info.run_id} registered as '{config.MODEL_NAME}'")


if __name__ == "__main__":
    main()
