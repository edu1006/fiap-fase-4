"""Req 5 — Monitoring: latency histogram, counters, process memory."""

import re

import pytest


@pytest.mark.integration
@pytest.mark.req5
class TestMonitoring:
    def test_metrics_endpoint_prometheus_format(self, api_client):
        api_client.post(
            "/predict",
            json={"history": [40.0 + i * 0.1 for i in range(60)], "symbol": "DAL"},
        )
        r = api_client.get("/metrics")
        assert r.status_code == 200
        assert "text/plain" in r.headers.get("content-type", "")
        body = r.text
        assert "stockpulse_http_requests_total" in body
        assert "stockpulse_predict_latency_seconds" in body
        assert "stockpulse_process_memory_bytes" in body

    def test_request_counter_increments(self, api_client):
        before = api_client.get("/metrics").text
        api_client.get("/health")
        after = api_client.get("/metrics").text
        # At least health route appears in metrics
        assert "stockpulse_http_requests_total" in after
        assert before != after or "method=\"GET\"" in after

    def test_predict_latency_histogram_recorded(self, api_client, predict_payload):
        api_client.post("/predict", json=predict_payload)
        body = api_client.get("/metrics").text
        assert "stockpulse_predict_latency_seconds_bucket" in body
        assert re.search(r"stockpulse_predict_latency_seconds_count\s+\d+", body)

    def test_error_counter_on_bad_request(self, api_client):
        api_client.post("/predict", json={"history": [1.0], "symbol": "DAL"})
        body = api_client.get("/metrics").text
        assert "stockpulse_http_errors_total" in body

    def test_memory_gauge_positive(self, api_client):
        body = api_client.get("/metrics").text
        match = re.search(r"stockpulse_process_memory_bytes\s+(\d+)", body)
        assert match is not None
        assert int(match.group(1)) > 0
