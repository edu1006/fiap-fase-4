"""Temporal preprocessing: scaling, sliding windows, temporal split."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    HORIZON_DAYS,
    SplitIndices,
    TARGET_COLUMN,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    WINDOW_SIZE,
)


@dataclass
class PreparedData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    dates_test: pd.DatetimeIndex
    y_test_original: np.ndarray


def _temporal_split_indices(n_sequences: int) -> SplitIndices:
    train_end = int(n_sequences * TRAIN_RATIO)
    val_end = train_end + int(n_sequences * VAL_RATIO)
    return SplitIndices(train_end=train_end, val_end=val_end)


def build_sequences(
    values: np.ndarray,
    window: int = WINDOW_SIZE,
    horizon: int = HORIZON_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for i in range(len(values) - window - horizon + 1):
        X.append(values[i : i + window])
        y.append(values[i + window + horizon - 1])
    return np.array(X), np.array(y).reshape(-1, 1)


def prepare_from_dataframe(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
    window: int = WINDOW_SIZE,
    horizon: int = HORIZON_DAYS,
) -> PreparedData:
    series = df[[target_column]].copy()
    series = series.ffill().bfill()
    if series.isna().any().any():
        raise ValueError("Target column still contains NaN after fill")

    values = series.values.astype(float)
    dates = pd.to_datetime(df["Date"]) if "Date" in df.columns else pd.RangeIndex(len(df))

    X_all, y_all = build_sequences(values, window=window, horizon=horizon)
    seq_dates = dates[window + horizon - 1 : window + horizon - 1 + len(y_all)]

    split = _temporal_split_indices(len(X_all))
    train_end, val_end = split.train_end, split.val_end

    train_values = values[: train_end + window + horizon - 1]
    scaler = MinMaxScaler()
    scaler.fit(train_values)

    scaled = scaler.transform(values)
    X_scaled, y_scaled = build_sequences(scaled, window=window, horizon=horizon)

    X_train = X_scaled[:train_end].reshape(-1, window, 1)
    y_train = y_scaled[:train_end]
    X_val = X_scaled[train_end:val_end].reshape(-1, window, 1)
    y_val = y_scaled[train_end:val_end]
    X_test = X_scaled[val_end:].reshape(-1, window, 1)
    y_test = y_scaled[val_end:]

    y_test_original = scaler.inverse_transform(y_test)
    dates_test = seq_dates[val_end:]

    return PreparedData(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        dates_test=dates_test,
        y_test_original=y_test_original.flatten(),
    )


def scale_history_for_inference(
    history: list[float],
    scaler: MinMaxScaler,
    window: int = WINDOW_SIZE,
) -> np.ndarray:
    if len(history) < window:
        raise ValueError(f"History must have at least {window} points, got {len(history)}")
    arr = np.array(history[-window:], dtype=float).reshape(-1, 1)
    scaled = scaler.transform(arr)
    return scaled.reshape(1, window, 1)
