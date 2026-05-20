"""Prometheus metrics for latency, requests and resource usage."""

import time

import psutil
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

REQUEST_COUNT = Counter(
    "stockpulse_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_ERRORS = Counter(
    "stockpulse_http_errors_total",
    "Total HTTP errors (4xx/5xx)",
    ["method", "endpoint", "status"],
)
PREDICT_LATENCY = Histogram(
    "stockpulse_predict_latency_seconds",
    "Latency of /predict endpoint in seconds",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
PROCESS_MEMORY_BYTES = Gauge(
    "stockpulse_process_memory_bytes",
    "RSS memory of API process",
)


def update_process_memory() -> None:
    PROCESS_MEMORY_BYTES.set(psutil.Process().memory_info().rss)


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response: Response = await call_next(request)
        elapsed = time.perf_counter() - start
        path = request.url.path
        status = str(response.status_code)
        REQUEST_COUNT.labels(request.method, path, status).inc()
        if response.status_code >= 400:
            REQUEST_ERRORS.labels(request.method, path, status).inc()
        if path == "/predict" and request.method == "POST":
            PREDICT_LATENCY.observe(elapsed)
        update_process_memory()
        return response


def metrics_payload() -> bytes:
    update_process_memory()
    return generate_latest()
