"""Hosted demo: read the pipeline state that GitHub Actions publishes on the `state` branch.

When the app runs without local data (e.g. on Streamlit Community Cloud), it downloads that
branch into AQI_HOME, the same fixed path the workflow writes to, so MLflow's absolute
artifact paths resolve. Locally, with data/ present, nothing here runs.
Must be imported before `aqi`, because aqi.config reads AQI_HOME at import time.
"""
from __future__ import annotations

import io
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

REPO_DATA = Path(__file__).resolve().parents[1] / "data" / "daily_raw.parquet"
# Must match AQI_HOME in .github/workflows/pipeline.yml (overridable for local testing).
DEMO_HOME = os.environ.get("AQI_DEMO_HOME", "/tmp/hanoi-aqi")
REPO = "vminh21/hanoi-aqi-mlops"
STATE_URL = os.environ.get("AQI_STATE_URL", f"https://codeload.github.com/{REPO}/tar.gz/refs/heads/state")
# For a private repo: a read-only token (Streamlit secret or env var) switches to the authenticated API.
TOKEN_VAR = "AQI_STATE_TOKEN"
STATE_ITEMS = ("data", "mlflow.db", "mlruns")


def enable_if_needed() -> bool:
    """Switch to demo mode when there is no local data (or AQI_DEMO=1). Returns demo mode."""
    forced = os.environ.get("AQI_DEMO") == "1"
    if "AQI_HOME" in os.environ:  # set by the user, or by us on an earlier rerun
        return forced
    if not forced and REPO_DATA.exists():
        return False
    os.environ["AQI_HOME"] = DEMO_HOME
    os.environ["AQI_DEMO"] = "1"
    # The database file is replaced on every refresh; never reuse a connection to the old one.
    os.environ.setdefault("MLFLOW_SQLALCHEMYSTORE_POOLCLASS", "NullPool")
    return True


def extract_state(archive: bytes, home: Path) -> None:
    """Unpack a GitHub branch tarball (one top-level folder) into home, replacing the old state."""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(tmp, filter="data")  # rejects absolute paths and links outside tmp
        (top,) = [p for p in Path(tmp).iterdir() if p.is_dir()]
        home.mkdir(parents=True, exist_ok=True)
        for item in STATE_ITEMS:
            src, dst = top / item, home / item
            if not src.exists():
                continue
            if dst.is_dir():
                shutil.rmtree(dst)
            elif dst.exists():
                dst.unlink()
            shutil.move(str(src), str(dst))


def download_state(home: Path, url: str | None = None) -> None:
    import requests

    token = os.environ.get(TOKEN_VAR)
    if url is None and token:
        url = f"https://api.github.com/repos/{REPO}/tarball/state"
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    else:
        url, headers = url or STATE_URL, {}
    resp = requests.get(url, headers=headers, timeout=120)
    resp.raise_for_status()
    extract_state(resp.content, home)
