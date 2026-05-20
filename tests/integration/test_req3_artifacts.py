"""Req 3 — Model persistence and reload for inference."""

import json

import joblib
import pytest
import tensorflow as tf

from src.config import model_config_path, model_path, metrics_path, scaler_path
from src.model.train import save_artifacts, train_model
from src.serving.inference import InferenceEngine


@pytest.mark.integration
@pytest.mark.req3
class TestArtifacts:
    def test_save_creates_required_files(self, prepared_data, tmp_path, monkeypatch):
        import src.config as cfg

        monkeypatch.setattr(cfg, "ARTIFACTS_DIR", tmp_path)
        model = train_model(prepared_data, epochs=2, batch_size=16, patience=1)
        metrics = {"mae": 1.0, "rmse": 1.5, "mape": 2.0}
        save_artifacts(model, prepared_data.scaler, metrics=metrics)

        assert (tmp_path / "model.keras").exists()
        assert (tmp_path / "scaler.pkl").exists()
        assert (tmp_path / "config.json").exists()
        assert (tmp_path / "metrics.json").exists()

    def test_keras_model_reload_predict(self, artifacts_in_project, trained_artifacts):
        model = tf.keras.models.load_model(model_path())
        history = trained_artifacts["last_window"]
        scaler = joblib.load(scaler_path())
        from src.data.preprocess import scale_history_for_inference

        X = scale_history_for_inference(history, scaler)
        pred = model.predict(X, verbose=0)
        assert pred.shape == (1, 1)
        assert float(pred[0, 0]) == pytest.approx(pred[0, 0])  # finite

    def test_config_json_fields(self, artifacts_in_project):
        with open(model_config_path(), encoding="utf-8") as f:
            cfg = json.load(f)
        assert "window" in cfg
        assert "horizon_days" in cfg
        assert "model_version" in cfg

    def test_metrics_json_valid(self, artifacts_in_project):
        with open(metrics_path(), encoding="utf-8") as f:
            metrics = json.load(f)
        assert all(k in metrics for k in ("mae", "rmse", "mape"))

    def test_inference_engine_load_and_predict(self, artifacts_in_project, trained_artifacts):
        engine = InferenceEngine()
        engine.load()
        assert engine.is_loaded
        result = engine.predict(trained_artifacts["last_window"])
        assert "predicted_close" in result
        assert result["predicted_close"] > 0
        assert result["horizon_days"] >= 1
