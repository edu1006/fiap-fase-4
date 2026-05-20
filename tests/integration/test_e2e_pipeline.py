"""End-to-end: raw data → preprocess → train → artifacts → API predict."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.integration
@pytest.mark.slow
class TestE2EPipeline:
    def test_full_pipeline_scripts_to_api(self, synthetic_history_df, tmp_path, monkeypatch):
        """Simulates deliverable flow without yfinance network."""
        from src.data.preprocess import prepare_from_dataframe
        from src.model.evaluate import evaluate_model
        from src.model.train import save_artifacts, train_model
        from src.serving.inference import InferenceEngine
        import src.config as cfg

        raw = tmp_path / "data" / "raw"
        raw.mkdir(parents=True)
        csv_path = raw / "dal_history.csv"
        synthetic_history_df.to_csv(csv_path, index=False)

        art = tmp_path / "artifacts"
        art.mkdir()
        monkeypatch.setattr(cfg, "DATA_RAW_DIR", raw)
        monkeypatch.setattr(cfg, "ARTIFACTS_DIR", art)
        monkeypatch.setattr(cfg, "model_path", lambda: art / "model.keras")
        monkeypatch.setattr(cfg, "scaler_path", lambda: art / "scaler.pkl")
        monkeypatch.setattr(cfg, "model_config_path", lambda: art / "config.json")
        monkeypatch.setattr(cfg, "metrics_path", lambda: art / "metrics.json")

        from src.data.fetch import load_raw

        df = load_raw(csv_path)
        data = prepare_from_dataframe(df)
        model = train_model(data, epochs=3, batch_size=16, patience=2)
        metrics = evaluate_model(model, data)
        save_artifacts(model, data.scaler, metrics=metrics)

        assert (art / "model.keras").exists()
        with open(art / "metrics.json", encoding="utf-8") as f:
            saved = json.load(f)
        assert saved["mae"] == metrics["mae"]

        engine = InferenceEngine()
        engine.model = None
        engine.scaler = None
        monkeypatch.setattr(
            "src.serving.inference.model_path",
            lambda: art / "model.keras",
        )
        monkeypatch.setattr(
            "src.serving.inference.scaler_path",
            lambda: art / "scaler.pkl",
        )
        monkeypatch.setattr(
            "src.serving.inference.model_config_path",
            lambda: art / "config.json",
        )
        engine.load()
        history = df["Close"].tail(60).tolist()
        out = engine.predict(history)
        assert out["predicted_close"] > 0

    def test_evaluate_script_runs(self, artifacts_in_project, synthetic_history_df):
        """evaluate.py against project artifacts and cached raw CSV."""
        from src.config import DATA_RAW_DIR, raw_csv_path

        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        synthetic_history_df.to_csv(raw_csv_path(), index=False)

        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "evaluate.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert "mae" in result.stdout
