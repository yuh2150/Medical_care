from __future__ import annotations

from types import SimpleNamespace

from medical_ai.agents.domain.models import AgentRequest, AgentResponse, CitationReference
from medical_ai.agents.graph.unified_graph import UnifiedState, build_unified_supervisor_graph


class _FakeRunAgent:
    def __init__(self, *, skin: bool = False):
        self.calls: list[AgentRequest] = []
        self._skin = skin

    def execute(self, request: AgentRequest) -> AgentResponse:
        self.calls.append(request)
        skin_payload = (
            {"release": "APPROVED", "requires_review": False, "images": [{"status": "ABSTAINED"}]}
            if self._skin
            else None
        )
        return AgentResponse(
            answer="Evidence-grounded response",
            citations=[
                CitationReference(
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    source_uri="s3://bucket/doc-1",
                    source_name="NCI PDQ",
                    score=0.92,
                )
            ],
            escalated=False,
            request_id=request.request_id,
            specialists_used=["rag"] if not self._skin else ["ml_inference", "rag"],
            skin_analysis=skin_payload,
            requires_clinician_review=self._skin,
            status="completed",
        )


class _FakeCareWorkflow:
    def __init__(self):
        self.calls = []

    def chat(self, payload, actor, token: str):
        self.calls.append((payload.message, actor.subject, token))
        return SimpleNamespace(
            agent="booking_agent",
            message="Bạn xác nhận đặt lịch khám ngày 2026-12-20, khung giờ 09:00-10:00? Chưa tạo cuộc hẹn.",
            requires_confirmation=True,
            confirmation_id="conf-123",
            status="pending_confirmation",
            structured_data={"action": {"tool": "book_appointment"}},
        )


def test_unified_graph_short_circuits_emergencies():
    run_agent = _FakeRunAgent()
    graph = build_unified_supervisor_graph(run_agent=run_agent)  # type: ignore[arg-type]
    req = AgentRequest(
        message="I have severe chest pain and cannot breathe",
        tenant_id="default",
        roles=frozenset({"customer"}),
        scopes=frozenset({"rag:read"}),
        request_id="req-emg",
    )
    out = graph.invoke(UnifiedState(request=req))
    assert out["lane"] == "emergency"
    assert out["escalated"] is True
    assert out["status"] == "refused"
    assert len(run_agent.calls) == 0


def test_unified_graph_routes_healthcare_analysis_and_enforces_skin_hold():
    run_agent = _FakeRunAgent(skin=True)
    graph = build_unified_supervisor_graph(run_agent=run_agent)  # type: ignore[arg-type]
    req = AgentRequest(
        message="Phân tích ảnh da này giúp tôi",
        image_uris=["s3://bucket/skin.png"],
        tenant_id="default",
        roles=frozenset({"doctor"}),
        scopes=frozenset({"ml:infer", "rag:read"}),
        request_id="req-skin",
    )
    out = graph.invoke(UnifiedState(request=req))
    assert out["lane"] == "healthcare_analysis"
    assert out["skin_analysis"]["release"] == "BLOCKED"
    assert out["skin_analysis"]["requires_review"] is True
    assert out["requires_clinician_review"] is True
    assert out["specialists_used"] == ["ml_inference", "rag"]


def test_unified_graph_routes_consultation_support_with_citations():
    run_agent = _FakeRunAgent()
    graph = build_unified_supervisor_graph(run_agent=run_agent)  # type: ignore[arg-type]
    req = AgentRequest(
        message="What are warning signs of melanoma?",
        tenant_id="default",
        roles=frozenset({"customer"}),
        scopes=frozenset({"rag:read", "kg:read"}),
        request_id="req-rag",
    )
    out = graph.invoke(UnifiedState(request=req))
    assert out["lane"] == "consultation_support"
    assert len(out["citations"]) == 1
    assert out["citations"][0]["document_id"] == "doc-1"
    assert out["total_latency_ms"] >= 0.0
    assert len(out["execution_trace"]) >= 2
    # Trace must never leak raw user message, PHI, or secrets
    trace_serialized = str(out["execution_trace"])
    assert "What are warning signs of melanoma?" not in trace_serialized


def test_unified_graph_routes_care_management_and_preserves_confirmation():
    run_agent = _FakeRunAgent()
    care_wf = _FakeCareWorkflow()
    graph = build_unified_supervisor_graph(
        run_agent=run_agent,  # type: ignore[arg-type]
        care_workflow=care_wf,  # type: ignore[arg-type]
    )
    req = AgentRequest(
        message="Đặt lịch khám Da liễu ngày mai",
        tenant_id="default",
        user_id="user-1",
        roles={"customer"},
        scopes={"rag:read", "appointments:read"},
        request_id="req-care",
    )
    out = graph.invoke(UnifiedState(request=req, actor_token="Bearer test-jwt"))
    assert out["lane"] == "care_management"
    assert out["requires_confirmation"] is True
    assert out["confirmation_id"] == "conf-123"
    assert out["status"] == "pending_confirmation"
    assert len(care_wf.calls) == 1
