"""Train the next-day PM2.5 model with a time-based split and log it to MLflow.

Each run trains a *holdout model* on the older data and scores it on the latest
test window. A quality gate then decides whether to register:

- it must beat the "tomorrow = today" baseline, and
- compared with the holdout model of the current production version on the same window:
  - same recipe (params + features), e.g. the weekly retrain: it may be at most
    TOLERANCE worse, so the model is refreshed every week rather than kept stale
    by a near coin-flip comparison;
  - new recipe: it must be strictly better.

If the gate passes, the same recipe is refit on every labelled day and that refit
is what gets registered, so production has seen the most recent data. The holdout
model stays logged with the run for fair evaluation later.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
# How much worse (MAE, µg/m³) a same-recipe retrain may be and still replace the current model.
TOLERANCE = 0.3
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
    refit_end: str | None = None  # last labelled day the registered model was fit on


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


def recipe_id(params: dict, cols: list[str]) -> str:
    """Short hash of what defines a model apart from its data: hyperparameters and features."""
    blob = json.dumps({"params": {k: params[k] for k in sorted(params)}, "features": list(cols)})
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def model_input(model, frame: pd.DataFrame) -> pd.DataFrame:
    """The columns this model was trained on, so older models still score on a wider feature frame."""
    schema = model.metadata.get_input_schema()
    return frame[schema.input_names()] if schema is not None else frame


def evaluation_model_uri(version: str | int) -> str:
    """URI of the model to *evaluate* a version with: its holdout model, never the refit.

    Versions registered before refitting existed are holdout models themselves.
    """
    client = mlflow.MlflowClient()
    mv = client.get_model_version(config.MODEL_NAME, str(version))
    holdout = client.get_run(mv.run_id).data.tags.get("holdout_model_uri")
    return holdout or f"models:/{config.MODEL_NAME}/{version}"


def _latest_version(client) -> str | None:
    versions = client.search_model_versions(f"name='{config.MODEL_NAME}'")
    return str(max(int(v.version) for v in versions)) if versions else None


def _version_recipe(client, version: str) -> str | None:
    """Recipe of a registered version; derived from params and schema for runs older than the tag."""
    mv = client.get_model_version(config.MODEL_NAME, version)
    run = client.get_run(mv.run_id)
    if "recipe" in run.data.tags:
        return run.data.tags["recipe"]
    try:
        params = {k: type(v)(run.data.params[k]) for k, v in DEFAULT_PARAMS.items()}
        model = mlflow.pyfunc.load_model(f"models:/{config.MODEL_NAME}/{version}")
        return recipe_id(params, model.metadata.get_input_schema().input_names())
    except (KeyError, ValueError, MlflowException):
        return None


def current_model_mae(test: pd.DataFrame) -> tuple[float | None, str | None]:
    """(MAE on this window, recipe) of the current production version's holdout model."""
    client = mlflow.MlflowClient()
    version = _latest_version(client)
    if version is None:
        print("No registered model yet; gating on the baseline only.")
        return None, None
    try:
        model = mlflow.pyfunc.load_model(evaluation_model_uri(version))
        mae = evaluate(test[TARGET], model.predict(model_input(model, test)))["mae"]
    except (MlflowException, KeyError) as err:
        # Its features are no longer produced, so it cannot be scored on this window.
        print(f"Current model v{version} is not comparable ({type(err).__name__}); gating on baseline only.")
        return None, None
    return mae, _version_recipe(client, version)


def gate(test_mae: float, baseline_mae: float, current_mae: float | None,
         same_recipe: bool) -> tuple[bool, str]:
    if test_mae >= baseline_mae:
        return False, f"test MAE {test_mae:.2f} does not beat baseline {baseline_mae:.2f}"
    if current_mae is None:
        return True, f"test MAE {test_mae:.2f} beats baseline {baseline_mae:.2f} (no comparable current model)"
    if same_recipe:
        if test_mae > current_mae + TOLERANCE:
            return False, (f"same recipe, but test MAE {test_mae:.2f} is more than {TOLERANCE} worse "
                           f"than current model {current_mae:.2f}")
        return True, (f"same recipe refresh: test MAE {test_mae:.2f} beats baseline {baseline_mae:.2f} "
                      f"and is within {TOLERANCE} of current model {current_mae:.2f}")
    if test_mae >= current_mae:
        return False, f"new recipe, but test MAE {test_mae:.2f} is not better than current model {current_mae:.2f}"
    return True, (f"new recipe: test MAE {test_mae:.2f} beats baseline {baseline_mae:.2f} "
                  f"and current model {current_mae:.2f}")


def train_model(daily: pd.DataFrame, params: dict | None = None,
                valid_days: int = 180, test_days: int = 180) -> TrainResult:
    params = {**DEFAULT_PARAMS, **(params or {})}
    feats = make_features(daily)
    train, valid, test = time_split(feats, valid_days, test_days)
    # A feature with no values in the train split (e.g. forecasts on a table without them) cannot be learned.
    cols = [c for c in feature_columns(feats) if train[c].notna().any()]

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(config.EXPERIMENT_NAME) is None:
        # Pin artifacts under AQI_HOME instead of the current directory.
        mlflow.create_experiment(config.EXPERIMENT_NAME, artifact_location=config.ARTIFACT_ROOT.as_uri())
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

        holdout = mlflow.sklearn.log_model(
            model,
            name="holdout_model",
            signature=infer_signature(train[cols], model.predict(train[cols])),
            skops_trusted_types=SKOPS_TRUSTED,
        )
        recipe = recipe_id(params, cols)
        mlflow.set_tags({"recipe": recipe, "holdout_model_uri": holdout.model_uri})

        # Quality gate, scored only with holdout models on the same window.
        test_mae = metrics["test"]["mae"]
        baseline_mae = metrics["test_baseline"]["mae"]
        current_mae, current_recipe = current_model_mae(test)
        if current_mae is not None:
            mlflow.log_metric("test_current_model_mae", current_mae)
        passed, reason = gate(test_mae, baseline_mae, current_mae, same_recipe=current_recipe == recipe)

        version = refit_end = None
        if passed:
            # Same recipe, refit on every labelled day so production knows the latest weeks.
            full = pd.concat([train, valid, test])
            final = HistGradientBoostingRegressor(random_state=42, **params).fit(full[cols], full[TARGET])
            refit_end = str(full.index.max().date())
            mlflow.log_params({"refit_end": refit_end, "n_refit": len(full)})
            info = mlflow.sklearn.log_model(
                final,
                name="model",
                signature=infer_signature(full[cols], final.predict(full[cols])),
                skops_trusted_types=SKOPS_TRUSTED,
            )
            version = str(mlflow.register_model(info.model_uri, config.MODEL_NAME).version)
            # Reference data for drift monitoring = what the production model learned from.
            with tempfile.TemporaryDirectory() as tmp:
                ref_path = Path(tmp) / "reference.parquet"
                full.to_parquet(ref_path)
                mlflow.log_artifact(str(ref_path))
                config.REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ref_path, config.REFERENCE_PATH)
        mlflow.set_tags({"registered": str(version is not None), "gate_reason": reason})

    return TrainResult(run.info.run_id, test_mae, baseline_mae, current_mae, version, reason, refit_end)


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
