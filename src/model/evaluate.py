"""Offline evaluation metrics: MAE, RMSE, MAPE."""

import numpy as np
from tensorflow import keras

from src.data.preprocess import PreparedData


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mask = y_true != 0
    if not mask.any():
        mape = float("nan")
    else:
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {"mae": mae, "rmse": rmse, "mape": mape}


def evaluate_model(model: keras.Model, data: PreparedData) -> dict[str, float]:
    y_pred_scaled = model.predict(data.X_test, verbose=0)
    y_pred = data.scaler.inverse_transform(y_pred_scaled).flatten()
    return compute_metrics(data.y_test_original, y_pred)
