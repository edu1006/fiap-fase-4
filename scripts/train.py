#!/usr/bin/env python3
"""Train LSTM and persist artifacts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.fetch import load_raw
from src.data.preprocess import prepare_from_dataframe
from src.model.evaluate import evaluate_model
from src.model.train import save_artifacts, train_model


def main() -> None:
    df = load_raw()
    data = prepare_from_dataframe(df)
    print(f"Train: {len(data.X_train)} | Val: {len(data.X_val)} | Test: {len(data.X_test)}")
    model = train_model(data, epochs=50)
    metrics = evaluate_model(model, data)
    print(f"Test metrics: {metrics}")
    save_artifacts(model, data.scaler, metrics=metrics)
    print("Artifacts saved to artifacts/")


if __name__ == "__main__":
    main()
