"""Shared fixtures for unit and integration tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    ARTIFACTS_DIR,
    DATA_RAW_DIR,
    HORIZON_DAYS,
    TARGET_COLUMN,
    WINDOW_SIZE,
    model_config_path,
    model_path,
    metrics_path,
    scaler_path,
)
from src.data.preprocess import prepare_from_dataframe
from src.model.evaluate import evaluate_model
from src.model.train import save_artifacts, train_model
from src.serving.inference import get_engine

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _synthetic_dal_history(n_days: int = 400) -> pd.DataFrame:
    """Deterministic synthetic close series for reproducible tests."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    close = 40 + np.cumsum(rng.normal(0, 0.5, n_days))
    close = np.maximum(close, 5.0)
    return pd.DataFrame(
        {
            "Date": dates,
            "Open": close * 0.99,
            "High": close * 1.02,
            "Low": close * 0.98,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n_days),
        }
    )


@pytest.fixture
def synthetic_history_df() -> pd.DataFrame:
    return _synthetic_dal_history()


@pytest.fixture
def synthetic_raw_csv(tmp_path, synthetic_history_df) -> Path:
    path = tmp_path / "dal_history.csv"
    synthetic_history_df.to_csv(path, index=False)
    return path


@pytest.fixture
def prepared_data(synthetic_history_df):
    return prepare_from_dataframe(synthetic_history_df)


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory) -> dict:
    """Train a lightweight model once per session for API/artifact tests."""
    work = tmp_path_factory.mktemp("artifacts_session")
    raw_path = work / "dal_history.csv"
    df = _synthetic_dal_history(400)
    df.to_csv(raw_path, index=False)

    data = prepare_from_dataframe(df)
    model = train_model(data, epochs=3, batch_size=16, patience=2)
    metrics = evaluate_model(model, data)

    art = work / "artifacts"
    art.mkdir()
    import joblib

    model.save(art / "model.keras")
    joblib.dump(data.scaler, art / "scaler.pkl")
    cfg = {
        "window": WINDOW_SIZE,
        "horizon_days": HORIZON_DAYS,
        "model_version": "test-1.0.0",
        "feature": TARGET_COLUMN,
    }
    with open(art / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    with open(art / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f)

    return {
        "dir": art,
        "metrics": metrics,
        "df": df,
        "scaler": data.scaler,
        "last_window": df[TARGET_COLUMN].tail(WINDOW_SIZE).tolist(),
    }


@pytest.fixture
def artifacts_in_project(trained_artifacts, monkeypatch):
    """Copy session artifacts into project artifacts/ for InferenceEngine."""
    import shutil

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    src = trained_artifacts["dir"]
    for name in ("model.keras", "scaler.pkl", "config.json", "metrics.json"):
        shutil.copy2(src / name, ARTIFACTS_DIR / name)
    get_engine.cache_clear()
    yield trained_artifacts
    get_engine.cache_clear()


@pytest.fixture
def api_client(artifacts_in_project):
    from fastapi.testclient import TestClient
    from src.serving.app import app

    get_engine.cache_clear()
    with TestClient(app) as client:
        yield client
    get_engine.cache_clear()


@pytest.fixture
def predict_payload(trained_artifacts) -> dict:
    return {
        "history": trained_artifacts["last_window"],
        "symbol": "DAL",
    }
