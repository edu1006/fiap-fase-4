"""FastAPI application."""

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST

from src.config import SYMBOL
from src.monitoring.metrics import MetricsMiddleware, metrics_payload
from src.serving.inference import get_engine
from src.serving.schemas import HealthResponse, PredictRequest, PredictResponse

app = FastAPI(
    title="StockPulse DAL API",
    description="LSTM close price forecasting for Delta Air Lines (DAL)",
    version="1.0.0",
)
app.add_middleware(MetricsMiddleware)


@app.get("/health", response_model=HealthResponse)
def health():
    engine = get_engine()
    return HealthResponse(
        status="ok" if engine.is_loaded else "degraded",
        model_loaded=engine.is_loaded,
        symbol=SYMBOL,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest):
    engine = get_engine()
    if not engine.is_loaded:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")
    try:
        result = engine.predict(body.history, symbol=body.symbol)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(**result)


@app.get("/metrics")
def metrics():
    return PlainTextResponse(metrics_payload(), media_type=CONTENT_TYPE_LATEST)
