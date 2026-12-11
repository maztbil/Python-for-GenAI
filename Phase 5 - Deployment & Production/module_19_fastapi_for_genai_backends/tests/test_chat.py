# tests/test_chat.py

from fastapi.testclient import TestClient
from src.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")


def test_chat_missing_auth():
    with TestClient(app) as client:
        response = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 403  # missing X-API-Key header


def test_chat_invalid_model():
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat",
            headers={"X-API-Key": "dev-key-123"},
            json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
        )
    assert response.status_code == 422  # pydantic validation error


# Run: pytest tests/ -v
