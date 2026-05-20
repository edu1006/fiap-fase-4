"""Model loading and prediction pipeline."""

from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.config import (
    HORIZON_DAYS,
    MODEL_VERSION,
    WINDOW_SIZE,
    model_config_path,
    model_path,
    scaler_path,
)
from src.data.preprocess import scale_history_for_inference


class InferenceEngine:
    def __init__(self) -> None:
        self.model: keras.Model | None = None
        self.scaler = None
        self.window = WINDOW_SIZE
        self.horizon_days = HORIZON_DAYS
        self.model_version = MODEL_VERSION

    def load(self) -> None:
        if not model_path().exists():
            raise FileNotFoundError(f"Model not found at {model_path()}")
        if not scaler_path().exists():
            raise FileNotFoundError(f"Scaler not found at {scaler_path()}")
        self.model = keras.models.load_model(model_path())
        self.scaler = joblib.load(scaler_path())
        if model_config_path().exists():
            with open(model_config_path(), encoding="utf-8") as f:
                cfg = json.load(f)
            self.window = cfg.get("window", WINDOW_SIZE)
            self.horizon_days = cfg.get("horizon_days", HORIZON_DAYS)
            self.model_version = cfg.get("model_version", MODEL_VERSION)

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.scaler is not None

    def predict(self, history: list[float], symbol: str = "DAL") -> dict:
        if not self.is_loaded:
            self.load()
        assert self.model is not None
        assert self.scaler is not None
        X = scale_history_for_inference(history, self.scaler, window=self.window)
        pred_scaled = self.model.predict(X, verbose=0)
        pred = float(self.scaler.inverse_transform(pred_scaled)[0, 0])
        return {
            "predicted_close": pred,
            "symbol": symbol,
            "horizon_days": self.horizon_days,
            "model_version": self.model_version,
        }


@lru_cache(maxsize=1)
def get_engine() -> InferenceEngine:
    engine = InferenceEngine()
    try:
        engine.load()
    except FileNotFoundError:
        pass
    return engine
