"""Download OHLCV data via yfinance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import DATA_RAW_DIR, END_DATE, START_DATE, SYMBOL, raw_csv_path


def fetch_history(
    symbol: str = SYMBOL,
    start: str = START_DATE,
    end: str = END_DATE,
) -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start, end=end, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data returned for {symbol} between {start} and {end}")
    df = df.reset_index()
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def save_raw(df: pd.DataFrame, path: Path | None = None) -> Path:
    path = path or raw_csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or raw_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}. Run scripts/download_data.py first.")
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.sort_values("Date").reset_index(drop=True)
