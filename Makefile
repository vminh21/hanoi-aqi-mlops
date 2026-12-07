PY := .venv/bin/python
export MLFLOW_DISABLE_AGENT_HINT=1

.PHONY: setup ingest update train predict report daily retrain serve ui grid monitor test mlflow-ui

setup:
	python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev,app]"

ingest:
	$(PY) -m aqi.ingest

update:
	$(PY) -m aqi.ingest --recent 30

train:
	$(PY) -m aqi.train

predict:
	$(PY) -m aqi.predict

daily:
	$(PY) -m aqi.flows daily

retrain:
	$(PY) -m aqi.flows retrain

serve:
	$(PY) -m aqi.flows serve

grid:
	$(PY) -m aqi.grid

ui:
	.venv/bin/streamlit run app/streamlit_app.py

monitor:
	$(PY) -m aqi.monitor

report:
	$(PY) -m aqi.report

test:
	.venv/bin/pytest -q

mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
