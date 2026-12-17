from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from medical_ai.agents.domain.models import AgentRequest, ToolResult
from medical_ai.agents.graph.nodes import build_plan, classify_intent
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.tools.fhir_tools import FhirTool
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.api.middleware.rate_limit import SlidingWindowRateLimitMiddleware
from medical_ai.api.schemas.agents import AgentRunRequest
from medical_ai.core.settings import ApplicationSettings


class _EchoTool:
    name = "rag"
    allowed_roles = frozenset({"customer", "clinician", "admin", "service"})
    required_scopes = frozenset({"rag:read"})
    risk_level = "low"
    idempotent = True

    def execute(self, request: AgentRequest) -> ToolResult:
        return ToolResult(tool_name=self.name, status="success", data={"echo": request.message})


def test_tool_registry_reuses_bounded_thread_pool_and_closes_cleanly():
    registry = ToolRegistry([_EchoTool()], max_workers=2)
    req = AgentRequest(
        message="hello",
        tenant_id="t1",
        roles=frozenset({"customer"}),
        scopes=frozenset({"rag:read"}),
        request_id="req-1",
    )
    first = registry.execute(tool_name="rag", request=req)
    pool_after_first = registry._executor
    second = registry.execute(tool_name="rag", request=req)
    pool_after_second = registry._executor

    assert first.status == "success"
    assert second.status == "success"
    assert pool_after_first is not None
    assert pool_after_first is pool_after_second

    registry.close()
    assert registry._executor is None


def test_build_plan_falls_back_when_web_search_and_fhir_unregistered():
    registry = ToolRegistry([_EchoTool()])
    for msg in ("What is the latest public health guidance?", "Check fhir patient record"):
        req = AgentRequest(
            message=msg,
            tenant_id="t1",
            roles=frozenset({"customer"}),
            scopes=frozenset({"rag:read"}),
            request_id="req-2",
        )
        state = AgentState(request=req)
        classified = classify_intent(state)
        state = state.model_copy(update=classified)
        planned = build_plan(state, registry)
        specialists = [step.specialist for step in planned["plan"]]
        assert "web_search" not in specialists
        assert "fhir" not in specialists
        assert "rag" in specialists


def test_fhir_tool_returns_structured_not_configured_result():
    class _DummyAdapter:
        def read_patient_context(self, *, tenant_id: str, subject_id: str) -> dict:
            return {}

    tool = FhirTool(_DummyAdapter())
    req = AgentRequest(
        message="check fhir",
        tenant_id="t1",
        roles=frozenset({"clinician"}),
        scopes=frozenset({"patient:read"}),
        request_id="req-3",
    )
    result = tool.execute(req)
    assert result.status == "unavailable"
    assert result.error_code == "capability_unavailable"


def test_rate_limit_middleware_enforces_429_and_exempts_health():
    app = FastAPI()
    app.add_middleware(SlidingWindowRateLimitMiddleware, max_requests=2, window_seconds=60, enabled=True)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/ping")
    def ping():
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/v1/ping").status_code == 200
    assert client.get("/v1/ping").status_code == 200
    blocked = client.get("/v1/ping")
    assert blocked.status_code == 429
    assert "Retry-After" in blocked.headers
    # Health checks stay exempt even when client is rate-limited
    assert client.get("/health").status_code == 200


def test_settings_refuses_default_postgres_credentials_in_production(monkeypatch):
    for var in ("FASTAPI_DATABASE_URL", "APP_DATABASE_URL", "DATABASE_URL", "POSTGRES_URL", "POSTGRES_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        ApplicationSettings.from_env()


def test_agent_run_request_forbids_extra_fields_and_invalid_date():
    with pytest.raises(ValidationError):
        AgentRunRequest(message="hello", unexpected_field="boom")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        AgentRunRequest(message="hello", appointment_date="not-a-date")
