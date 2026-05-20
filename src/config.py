"""Central configuration for StockPulse DAL."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

SYMBOL = "DAL"
START_DATE = "2018-01-01"
END_DATE = date.today().isoformat()
TARGET_COLUMN = "Close"
WINDOW_SIZE = 60
HORIZON_DAYS = 1
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42
MODEL_VERSION = "1.0.0"


@dataclass(frozen=True)
class SplitIndices:
    train_end: int
    val_end: int


def raw_csv_path(symbol: str = SYMBOL) -> Path:
    return DATA_RAW_DIR / f"{symbol.lower()}_history.csv"


def model_path() -> Path:
    return ARTIFACTS_DIR / "model.keras"


def scaler_path() -> Path:
    return ARTIFACTS_DIR / "scaler.pkl"


def metrics_path() -> Path:
    return ARTIFACTS_DIR / "metrics.json"


def model_config_path() -> Path:
    return ARTIFACTS_DIR / "config.json"
