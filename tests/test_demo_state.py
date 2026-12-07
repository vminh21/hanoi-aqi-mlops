import io
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import demo_state  # noqa: E402


def _tarball(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"hanoi-aqi-mlops-state/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_state_replaces_old_state(tmp_path):
    home = tmp_path / "home"
    (home / "data").mkdir(parents=True)
    (home / "data" / "stale.parquet").write_bytes(b"old")
    archive = _tarball({"data/daily_raw.parquet": b"new", "mlflow.db": b"db",
                        "mlruns/1/x": b"a", "README.md": b"ignored"})
    demo_state.extract_state(archive, home)
    assert (home / "data" / "daily_raw.parquet").read_bytes() == b"new"
    assert not (home / "data" / "stale.parquet").exists()
    assert (home / "mlflow.db").exists() and (home / "mlruns" / "1" / "x").exists()
    assert not (home / "README.md").exists()


def test_demo_mode_only_without_local_data(tmp_path, monkeypatch):
    monkeypatch.delenv("AQI_HOME", raising=False)
    monkeypatch.delenv("AQI_DEMO", raising=False)
    monkeypatch.setattr(demo_state, "REPO_DATA", tmp_path / "missing.parquet")
    assert demo_state.enable_if_needed()
    assert demo_state.os.environ["AQI_HOME"] == demo_state.DEMO_HOME

    monkeypatch.delenv("AQI_HOME")
    monkeypatch.delenv("AQI_DEMO")
    present = tmp_path / "daily_raw.parquet"
    present.write_bytes(b"x")
    monkeypatch.setattr(demo_state, "REPO_DATA", present)
    assert not demo_state.enable_if_needed()
    assert "AQI_HOME" not in demo_state.os.environ
