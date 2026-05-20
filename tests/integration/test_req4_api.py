"""Req 4 — REST API: health, predict, validation, OpenAPI."""

import pytest

from src.config import WINDOW_SIZE


@pytest.mark.integration
@pytest.mark.req4
class TestAPI:
    def test_health_ok_with_model(self, api_client):
        r = api_client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["symbol"] == "DAL"

    def test_predict_success(self, api_client, predict_payload):
        r = api_client.post("/predict", json=predict_payload)
        assert r.status_code == 200
        body = r.json()
        assert body["symbol"] == "DAL"
        assert body["predicted_close"] > 0
        assert body["horizon_days"] >= 1
        assert "model_version" in body

    def test_predict_exactly_window_points(self, api_client, predict_payload):
        payload = {"history": predict_payload["history"][:WINDOW_SIZE], "symbol": "DAL"}
        r = api_client.post("/predict", json=payload)
        assert r.status_code == 200

    def test_predict_more_than_window_uses_tail(self, api_client, predict_payload):
        extended = predict_payload["history"] + [50.0, 51.0, 52.0]
        r = api_client.post("/predict", json={"history": extended, "symbol": "DAL"})
        assert r.status_code == 200

    def test_predict_rejects_short_history(self, api_client):
        r = api_client.post("/predict", json={"history": [40.0] * 10, "symbol": "DAL"})
        assert r.status_code == 422

    def test_predict_rejects_non_positive_prices(self, api_client, predict_payload):
        bad = predict_payload["history"].copy()
        bad[-1] = -1.0
        r = api_client.post("/predict", json={"history": bad, "symbol": "DAL"})
        assert r.status_code == 422

    def test_predict_503_without_model(self, monkeypatch):
        from fastapi.testclient import TestClient
        from src.serving.app import app, get_engine

        class EmptyEngine:
            is_loaded = False

            def predict(self, *args, **kwargs):
                raise RuntimeError("should not be called")

        get_engine.cache_clear()
        monkeypatch.setattr("src.serving.app.get_engine", lambda: EmptyEngine())
        with TestClient(app) as client:
            r = client.post("/predict", json={"history": [40.0] * WINDOW_SIZE})
        assert r.status_code == 503
        get_engine.cache_clear()

    def test_openapi_docs_available(self, api_client):
        r = api_client.get("/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        assert "/predict" in schema["paths"]
        assert "/health" in schema["paths"]
