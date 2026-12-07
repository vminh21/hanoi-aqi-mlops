"""Training, refit and quality gate, against a throwaway MLflow store in tmp_path."""
import mlflow
import numpy as np
import pandas as pd
import pytest

from aqi import config, train


@pytest.fixture
def isolated_mlflow(tmp_path, monkeypatch):
    # train_model sets the tracking URI from config, so patch config, not just mlflow.
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(config, "REFERENCE_PATH", tmp_path / "reference.parquet")
    monkeypatch.setattr(config, "PREDICTIONS_DIR", tmp_path / "predictions")
    monkeypatch.chdir(tmp_path)  # artifacts (mlruns/) land here too
    yield tmp_path
    mlflow.set_tracking_uri(None)


def synthetic_daily(days: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=days, freq="D")
    rain = rng.gamma(1.0, 3.0, days)
    pm = np.empty(days)
    pm[0] = 40
    for i in range(1, days):  # persistent series that rain pulls down
        pm[i] = max(5, 0.7 * pm[i - 1] + 12 - 1.5 * rain[i - 1] + rng.normal(0, 4))
    return pd.DataFrame({
        "pm25_mean": pm, "pm25_max": pm * 1.5,
        "temperature_2m_mean": 25 + rng.normal(0, 3, days),
        "relative_humidity_2m_mean": 75 + rng.normal(0, 5, days),
        "precipitation_sum": rain,
        "wind_speed_10m_max": 10 + rng.normal(0, 2, days),
        "wind_direction_10m_dominant": rng.uniform(0, 360, days),
    }, index=idx)


def test_gate_rules():
    assert not train.gate(12, 11, None, same_recipe=True)[0]            # loses to baseline
    assert train.gate(10, 11, None, same_recipe=False)[0]               # no current model
    assert train.gate(10.2, 11, 10.0, same_recipe=True)[0]              # small slip allowed
    assert not train.gate(10.2, 11, 10.0, same_recipe=False)[0]         # new recipe must win
    assert not train.gate(10.0 + train.TOLERANCE + .01, 11, 10.0, same_recipe=True)[0]


def test_registers_refit_and_gates_on_holdout(isolated_mlflow):
    daily = synthetic_daily()
    first = train.train_model(daily, valid_days=60, test_days=60)
    assert first.registered_version == "1"
    # The registered model is the refit on every labelled day, not just the train split.
    assert first.refit_end == str(daily.index[-2].date())  # last day that has a next-day target

    client = mlflow.MlflowClient()
    run = client.get_run(first.run_id)
    assert run.data.params["refit_end"] == first.refit_end
    assert run.data.params["train_end"] < first.refit_end
    # Evaluation uses the holdout model, which never saw the test window.
    assert train.evaluation_model_uri("1") == run.data.tags["holdout_model_uri"]

    # Same data and recipe again: current MAE comes from v1's holdout model, so it ties exactly.
    second = train.train_model(daily, valid_days=60, test_days=60)
    assert second.current_mae == pytest.approx(first.test_mae)
    assert "same recipe" in second.reason and second.registered_version == "2"
    assert config.REFERENCE_PATH.exists()
