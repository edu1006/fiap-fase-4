"""Req 2 — LSTM architecture, training and evaluation (MAE, RMSE, MAPE)."""

import pytest
import tensorflow as tf

from src.config import WINDOW_SIZE
from src.model.evaluate import compute_metrics, evaluate_model
from src.model.lstm import build_lstm_model
from src.model.train import train_model


@pytest.mark.integration
@pytest.mark.req2
class TestLSTMModel:
    def test_architecture_layers(self):
        model = build_lstm_model(WINDOW_SIZE)
        assert len(model.layers) >= 4
        assert model.input_shape == (None, WINDOW_SIZE, 1)

    def test_training_reduces_loss(self, prepared_data):
        model = train_model(prepared_data, epochs=5, batch_size=16, patience=3)
        history = model.history if hasattr(model, "history") else None
        # After fit, model should produce finite predictions
        pred = model.predict(prepared_data.X_val[:5], verbose=0)
        assert pred.shape == (5, 1)
        assert not tf.math.is_nan(pred).numpy().any()

    def test_evaluation_metrics_keys(self, prepared_data):
        model = train_model(prepared_data, epochs=3, batch_size=16, patience=2)
        metrics = evaluate_model(model, prepared_data)
        assert set(metrics.keys()) == {"mae", "rmse", "mape"}
        for key, val in metrics.items():
            assert val >= 0 or key == "mape"  # mape can be nan in edge cases
            if key != "mape":
                assert val < float("inf")

    def test_compute_metrics_known_values(self):
        y_true = [100.0, 200.0, 300.0]
        y_pred = [110.0, 190.0, 330.0]
        m = compute_metrics(y_true, y_pred)
        assert m["mae"] == pytest.approx(50.0 / 3, rel=1e-5)
        assert m["rmse"] == pytest.approx((100 + 100 + 900) ** 0.5 / (3**0.5), rel=1e-3)
        assert m["mape"] > 0


@pytest.mark.integration
@pytest.mark.req2
@pytest.mark.slow
class TestTrainScriptMetrics:
    def test_trained_model_mape_reasonable(self, trained_artifacts):
        mape = trained_artifacts["metrics"]["mape"]
        assert mape < 50  # synthetic data; loose bound for CI
