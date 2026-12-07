PY := .venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: setup ingest train predict report test mlflow-ui

setup:
	python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"

ingest:
	$(PY) -m aqi.ingest

train:
	$(PY) -m aqi.train

predict:
	$(PY) -m aqi.predict

report:
	$(PY) -m aqi.report

test:
	.venv/bin/pytest -q

mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
