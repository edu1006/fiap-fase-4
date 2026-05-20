"""Pydantic request/response schemas."""

from pydantic import BaseModel, Field, field_validator

from src.config import SYMBOL, WINDOW_SIZE


class PredictRequest(BaseModel):
    history: list[float] = Field(
        ...,
        description=f"Historical close prices; minimum {WINDOW_SIZE} points",
        min_length=WINDOW_SIZE,
    )
    symbol: str = Field(default=SYMBOL, description="Ticker symbol")

    @field_validator("history")
    @classmethod
    def validate_positive_prices(cls, v: list[float]) -> list[float]:
        if any(p <= 0 for p in v):
            raise ValueError("All prices must be positive")
        return v


class PredictResponse(BaseModel):
    predicted_close: float
    symbol: str
    horizon_days: int
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    symbol: str
