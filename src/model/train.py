"""Training utilities."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import (
    ARTIFACTS_DIR,
    HORIZON_DAYS,
    MODEL_VERSION,
    RANDOM_SEED,
    WINDOW_SIZE,
    model_config_path,
    model_path,
    scaler_path,
)
from src.data.preprocess import PreparedData
from src.model.lstm import build_lstm_model


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def train_model(
    data: PreparedData,
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 10,
) -> keras.Model:
    set_seed()
    model = build_lstm_model(window=WINDOW_SIZE)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
        )
    ]
    model.fit(
        data.X_train,
        data.y_train,
        validation_data=(data.X_val, data.y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )
    return model


def save_artifacts(model: keras.Model, scaler, metrics: dict | None = None) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(model_path())
    joblib.dump(scaler, scaler_path())
    config = {
        "window": WINDOW_SIZE,
        "horizon_days": HORIZON_DAYS,
        "model_version": MODEL_VERSION,
        "feature": "Close",
    }
    with open(model_config_path(), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    if metrics is not None:
        from src.config import metrics_path

        with open(metrics_path(), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
