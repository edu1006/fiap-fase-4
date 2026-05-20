#!/usr/bin/env python3
"""Evaluate saved model on hold-out test set."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tensorflow as tf

from src.config import metrics_path, model_path
from src.data.fetch import load_raw
from src.data.preprocess import prepare_from_dataframe
from src.model.evaluate import evaluate_model


def main() -> None:
    df = load_raw()
    data = prepare_from_dataframe(df)
    model = tf.keras.models.load_model(model_path())
    metrics = evaluate_model(model, data)
    print(json.dumps(metrics, indent=2))
    metrics_path().parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path(), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
