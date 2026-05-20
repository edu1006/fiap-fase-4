"""LSTM architecture for close price forecasting."""

import tensorflow as tf
from tensorflow import keras


def build_lstm_model(window: int, units_1: int = 64, units_2: int = 32, dropout: float = 0.2) -> keras.Model:
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(window, 1)),
            keras.layers.LSTM(units_1, return_sequences=True),
            keras.layers.Dropout(dropout),
            keras.layers.LSTM(units_2),
            keras.layers.Dropout(dropout),
            keras.layers.Dense(1),
        ],
        name="stockpulse_lstm",
    )
    model.compile(optimizer=keras.optimizers.Adam(), loss="mse", metrics=["mae"])
    return model
