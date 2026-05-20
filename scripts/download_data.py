#!/usr/bin/env python3
"""Download DAL history via yfinance and cache to data/raw/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import SYMBOL
from src.data.fetch import fetch_history, save_raw


def main() -> None:
    print(f"Downloading {SYMBOL}...")
    df = fetch_history()
    path = save_raw(df)
    print(f"Saved {len(df)} rows to {path}")


if __name__ == "__main__":
    main()
