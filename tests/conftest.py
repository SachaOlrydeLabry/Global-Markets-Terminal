"""Shared fixtures. Tests use a temporary DuckDB file and synthetic data clearly marked as such:
mocked/synthetic data never leaves the test environment."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def tmp_db(tmp_path, monkeypatch):
    os.environ["GMT_DATA_DIR"] = str(tmp_path)
    from terminal import storage

    conn = storage.reset_connection_for_tests(tmp_path / "test.duckdb")
    yield conn


@pytest.fixture()
def synthetic_prices() -> pd.Series:
    """SYNTHETIC geometric Brownian motion path (test-only)."""
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2020-01-01", periods=800)
    r = rng.normal(0.0004, 0.01, len(idx))
    return pd.Series(100 * np.exp(np.cumsum(r)), index=idx, name="SYNTH")
