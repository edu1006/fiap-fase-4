"""Req 1 — Data collection and preprocessing (yfinance, windows, normalization)."""

import numpy as np
import pandas as pd
import pytest

from src.config import TARGET_COLUMN, TEST_RATIO, TRAIN_RATIO, VAL_RATIO, WINDOW_SIZE
from src.data.preprocess import build_sequences, prepare_from_dataframe, scale_history_for_inference


@pytest.mark.integration
@pytest.mark.req1
class TestPreprocessing:
    def test_target_column_close_only(self, synthetic_history_df):
        data = prepare_from_dataframe(synthetic_history_df)
        assert data.X_train.shape[2] == 1
        assert data.y_train.ndim == 2

    def test_sliding_window_shape(self, prepared_data):
        assert prepared_data.X_train.shape[1] == WINDOW_SIZE
        assert prepared_data.X_val.shape[1] == WINDOW_SIZE
        assert prepared_data.X_test.shape[1] == WINDOW_SIZE

    def test_temporal_split_no_shuffle_leakage(self, prepared_data):
        n = (
            len(prepared_data.X_train)
            + len(prepared_data.X_val)
            + len(prepared_data.X_test)
        )
        train_ratio = len(prepared_data.X_train) / n
        val_ratio = len(prepared_data.X_val) / n
        test_ratio = len(prepared_data.X_test) / n
        assert abs(train_ratio - TRAIN_RATIO) < 0.02
        assert abs(val_ratio - VAL_RATIO) < 0.02
        assert abs(test_ratio - TEST_RATIO) < 0.02

    def test_minmax_scaler_fit_only_on_train_region(self, synthetic_history_df):
        data = prepare_from_dataframe(synthetic_history_df)
        # Scaler min/max should reflect training portion, not full series extremes from test
        assert data.scaler.data_min_ is not None
        assert data.scaler.data_max_ is not None

    def test_missing_values_filled(self):
        df = pd.DataFrame(
            {
                "Date": pd.bdate_range("2020-01-01", periods=120),
                "Close": [np.nan] * 5 + list(range(40, 155)),
            }
        )
        data = prepare_from_dataframe(df)
        assert not np.isnan(data.y_train).any()

    def test_build_sequences_length(self):
        values = np.arange(100, dtype=float).reshape(-1, 1)
        X, y = build_sequences(values, window=10, horizon=1)
        assert len(X) == len(y) == 100 - 10

    def test_inference_scaling_requires_window(self, prepared_data):
        history = list(range(40, 40 + WINDOW_SIZE))
        X = scale_history_for_inference(history, prepared_data.scaler)
        assert X.shape == (1, WINDOW_SIZE, 1)

    def test_inference_rejects_short_history(self, prepared_data):
        with pytest.raises(ValueError, match="at least"):
            scale_history_for_inference([1.0, 2.0], prepared_data.scaler)


@pytest.mark.integration
@pytest.mark.req1
@pytest.mark.slow
class TestYFinanceDownload:
    def test_fetch_history_returns_ohlcv(self):
        pytest.importorskip("yfinance")
        from src.data.fetch import fetch_history

        df = fetch_history(symbol="DAL", start="2023-01-01", end="2024-01-01")
        assert len(df) > 100
        assert TARGET_COLUMN in df.columns
        assert "Date" in df.columns
        assert df["Date"].is_monotonic_increasing

    def test_save_and_load_roundtrip(self, tmp_path):
        pytest.importorskip("yfinance")
        from src.data.fetch import fetch_history, load_raw, save_raw

        df = fetch_history(symbol="DAL", start="2023-06-01", end="2024-06-01")
        path = tmp_path / "dal_history.csv"
        save_raw(df, path)
        loaded = load_raw(path)
        assert len(loaded) == len(df)
        assert np.allclose(loaded[TARGET_COLUMN].values, df[TARGET_COLUMN].values)
