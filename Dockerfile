# One image for the batch pipeline and the app.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

WORKDIR /app
# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml README.md LICENSE ./
COPY src/aqi/__init__.py src/aqi/__init__.py
RUN pip install -e ".[app]"
COPY src ./src
COPY app ./app
COPY .streamlit ./.streamlit

# State lives outside the image: mount data/, mlruns/ and the MLflow database.
VOLUME ["/app/data", "/app/mlruns", "/app/store"]
ENV MLFLOW_TRACKING_URI=sqlite:////app/store/mlflow.db

ENTRYPOINT ["python", "-m", "aqi.flows"]
CMD ["serve"]
