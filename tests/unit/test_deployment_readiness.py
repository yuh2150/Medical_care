from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient
from starlette.requests import Request

from medical_ai.bootstrap.api import create_app
from medical_ai.platform.observability.metrics import ObservabilityMetrics

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "infrastructure" / "helm" / "medicalcare-mlops"


def test_readiness_returns_503_when_model_is_missing():
    predictor = SimpleNamespace(load=lambda: None, status=lambda: {"loaded": False})
    settings = SimpleNamespace(database_init_on_startup=False, model_preload_on_startup=False)
    app = create_app(SimpleNamespace(settings=settings, model_predictor=predictor))
    with TestClient(app) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_readiness_returns_503_without_leaking_model_resolution_error():
    def unavailable():
        raise RuntimeError("private registry URI must not enter the response")

    predictor = SimpleNamespace(load=unavailable, status=lambda: {"loaded": False})
    settings = SimpleNamespace(database_init_on_startup=False, model_preload_on_startup=False)
    app = create_app(SimpleNamespace(settings=settings, model_predictor=predictor))
    with TestClient(app) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert "private registry URI" not in response.text


def test_metrics_middleware_does_not_hide_request_failure():
    middleware_class = ObservabilityMetrics.middleware(object(), "test")
    middleware = middleware_class(lambda *_args: None)
    request = Request({
        "type": "http", "method": "GET", "path": "/failing", "headers": [],
        "_observability_http_recorded": True,
    })

    async def fail(_request):
        raise RuntimeError("request failure")

    with pytest.raises(RuntimeError, match="request failure"):
        asyncio.run(middleware.dispatch(request, fail))


def test_chart_declares_nginx_body_limit_and_explicit_runtime_secrets():
    metadata = yaml.safe_load((CHART / "Chart.yaml").read_text(encoding="utf-8"))
    values = yaml.safe_load((CHART / "values.yaml").read_text(encoding="utf-8"))
    staging = yaml.safe_load((ROOT / "deployments" / "staging" / "values.yaml").read_text(encoding="utf-8"))
    production = yaml.safe_load((ROOT / "deployments" / "prod" / "values.yaml").read_text(encoding="utf-8"))
    ingress = (CHART / "templates" / "ingress.yaml").read_text(encoding="utf-8")
    assert metadata["apiVersion"] == "v2"
    assert values["ingress"]["bodySize"] == "21m"
    assert "nginx.ingress.kubernetes.io/proxy-body-size" in ingress
    for environment in (staging, production):
        assert environment["secretEnv"]["existingSecret"]
        assert environment["env"]["DATABASE_INIT_ON_STARTUP"] == "false"
        assert environment["ingress"]["enabled"] is False


def test_postgres_test_compose_is_separate_and_ephemeral():
    compose = yaml.safe_load((ROOT / "infrastructure" / "compose" / "postgres.test.yaml").read_text(encoding="utf-8"))
    postgres = compose["services"]["postgres"]
    assert compose["name"] == "medicalcare-pgtest"
    assert postgres["environment"]["POSTGRES_DB"] == "medicalcare_test"
    assert postgres["ports"] == ["127.0.0.1:55434:5432"]
    assert "/var/lib/postgresql/data" in postgres["tmpfs"]
    assert "volumes" not in postgres
