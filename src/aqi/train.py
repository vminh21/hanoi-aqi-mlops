"""Train the next-day PM2.5 model with a time-based split and log it to MLflow.

A new model is registered only if it passes a quality gate: it must beat the
"tomorrow = today" baseline and must not be worse than the currently registered
model, both measured on the same (latest) test window.
On a tie the current model is kept.
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from aqi import config
from aqi.features import TARGET, feature_columns, make_features

DEFAULT_PARAMS = {"learning_rate": 0.05, "max_iter": 300, "max_depth": 4}
# We train these models ourselves, so trust only the one type skops flags for them.
SKOPS_TRUSTED = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


@dataclass
class TrainResult:
    run_id: str
    test_mae: float
    baseline_mae: float
    current_mae: float | None  # registered model on the same test window, if any
    registered_version: str | None
    reason: str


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


def current_model_mae(test: pd.DataFrame, cols: list[str]) -> float | None:
    """MAE of the latest registered model on this test window, or None if there is none."""
    try:
        model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/latest")
        return evaluate(test[TARGET], model.predict(test[cols]))["mae"]
    except MlflowException as err:
        # No registered model yet, or its input schema no longer matches the features.
        print(f"No comparable registered model ({type(err).__name__}); gating on baseline only.")
        return None


def train_model(daily: pd.DataFrame, params: dict | None = None,
                valid_days: int = 180, test_days: int = 180) -> TrainResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    feats = make_features(daily)
    train, valid, test = time_split(feats, valid_days, test_days)
    cols = feature_columns(feats)

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    with mlflow.start_run() as run:
        mlflow.log_params({**params,
                           "train_start": str(train.index.min().date()),
                           "train_end": str(train.index.max().date()),
                           "test_end": str(test.index.max().date()),
                           "n_train": len(train)})

        model = HistGradientBoostingRegressor(random_state=42, **params)
        model.fit(train[cols], train[TARGET])

        metrics = {}
        for name, part in [("valid", valid), ("test", test)]:
            model_m = evaluate(part[TARGET], model.predict(part[cols]))
            base_m = evaluate(part[TARGET], part["pm25_today"])  # tomorrow = today
            metrics[name], metrics[f"{name}_baseline"] = model_m, base_m
            mlflow.log_metrics({f"{name}_{k}": v for k, v in model_m.items()})
            mlflow.log_metrics({f"{name}_baseline_{k}": v for k, v in base_m.items()})
            print(f"{name:5s}  model MAE={model_m['mae']:.2f}  baseline MAE={base_m['mae']:.2f}")

        # Training features are the reference data for drift monitoring; keep them with the run.
        tmp_dir = Path(tempfile.mkdtemp())
        ref_path = tmp_dir / "reference.parquet"
        train.to_parquet(ref_path)
        mlflow.log_artifact(str(ref_path))

        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(train[cols], model.predict(train[cols])),
            skops_trusted_types=SKOPS_TRUSTED,
        )

        # Quality gate.
        test_mae = metrics["test"]["mae"]
        baseline_mae = metrics["test_baseline"]["mae"]
        current_mae = current_model_mae(test, cols)
        if current_mae is not None:
            mlflow.log_metric("test_current_model_mae", current_mae)

        if test_mae >= baseline_mae:
            version, reason = None, f"test MAE {test_mae:.2f} does not beat baseline {baseline_mae:.2f}"
        elif current_mae is not None and test_mae >= current_mae:
            # Ties keep the current model, so the registry only grows when a model is better.
            version, reason = None, f"test MAE {test_mae:.2f} is not better than current model {current_mae:.2f}"
        else:
            version = mlflow.register_model(info.model_uri, config.MODEL_NAME).version
            reason = f"test MAE {test_mae:.2f} beats baseline {baseline_mae:.2f}" + (
                f" and current model {current_mae:.2f}" if current_mae is not None else "")
        mlflow.set_tags({"registered": str(version is not None), "gate_reason": reason})
        if version is not None:
            # The local copy always belongs to the model in production.
            shutil.copy(ref_path, config.REFERENCE_PATH)
        shutil.rmtree(tmp_dir)

    return TrainResult(run.info.run_id, test_mae, baseline_mae, current_mae, version, reason)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valid-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=180)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_PARAMS["learning_rate"])
    parser.add_argument("--max-iter", type=int, default=DEFAULT_PARAMS["max_iter"])
    parser.add_argument("--max-depth", type=int, default=DEFAULT_PARAMS["max_depth"])
    args = parser.parse_args()

    result = train_model(
        pd.read_parquet(config.RAW_PATH),
        params={"learning_rate": args.learning_rate, "max_iter": args.max_iter,
                "max_depth": args.max_depth},
        valid_days=args.valid_days, test_days=args.test_days,
    )
    status = f"registered as '{config.MODEL_NAME}' v{result.registered_version}" \
        if result.registered_version else "NOT registered"
    print(f"Run {result.run_id}: {status} ({result.reason})")


if __name__ == "__main__":
    main()
