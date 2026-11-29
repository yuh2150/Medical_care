from __future__ import annotations

from fastapi.testclient import TestClient

from medical_ai.bootstrap.api import create_app


def test_create_app_serves_health_without_external_services():
    with TestClient(create_app()) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
