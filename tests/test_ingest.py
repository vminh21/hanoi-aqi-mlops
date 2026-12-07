import pandas as pd

from aqi.ingest import upsert


def _frame(start, values):
    idx = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"pm25_mean": values}, index=idx)


def test_upsert_overwrites_overlap_and_appends():
    old = _frame("2024-01-01", [1.0, 2.0, 3.0])
    new = _frame("2024-01-03", [30.0, 40.0])  # revises Jan 3, adds Jan 4
    merged = upsert(old, new)
    assert merged["pm25_mean"].tolist() == [1.0, 2.0, 30.0, 40.0]
    assert merged.index.is_unique and merged.index.is_monotonic_increasing


def test_upsert_is_idempotent():
    old = _frame("2024-01-01", [1.0, 2.0, 3.0])
    new = _frame("2024-01-02", [20.0, 30.0])
    once = upsert(old, new)
    pd.testing.assert_frame_equal(once, upsert(once, new))


def test_update_recent_saves_data_but_flags_incomplete_yesterday(tmp_path, monkeypatch):
    from datetime import date

    import numpy as np
    import pytest

    from aqi import config, ingest

    monkeypatch.setattr(config, "RAW_PATH", tmp_path / "daily.parquet")
    monkeypatch.setattr(config, "today", lambda: date(2024, 1, 4))
    cols = ingest.WEATHER_VARS
    old = _frame("2024-01-01", [1.0, 2.0]).assign(**{c: 1.0 for c in cols})
    old.to_parquet(config.RAW_PATH)

    def fake_build_daily(start, end):
        new = _frame("2024-01-02", [20.0, 30.0]).assign(**{c: 1.0 for c in cols})
        new.loc["2024-01-03", "precipitation_sum"] = np.nan  # yesterday's weather not published
        return new

    monkeypatch.setattr(ingest, "build_daily", fake_build_daily)
    with pytest.raises(ingest.IncompleteData, match="precipitation_sum"):
        ingest.update_recent(days=2)
    saved = pd.read_parquet(config.RAW_PATH)
    assert saved["pm25_mean"].tolist() == [1.0, 20.0, 30.0]
