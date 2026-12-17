"""Unified LangGraph supervisor coordinating Healthcare Analysis, Consultation Support, and Care Management."""

from __future__ import annotations

import time
import unicodedata
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from medical_ai.agents.domain.chat import ChatRequest
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.agents.policies.emergency_policy import EmergencyPolicy

if TYPE_CHECKING:
    from medical_ai.agents.application.run_agent import RunAgent
    from medical_ai.agents.graph.workflow import ConversationWorkflow


LaneName = Literal[
    "emergency",
    "healthcare_analysis",
    "consultation_support",
    "care_management",
]

_ANALYSIS_KEYWORDS = (
    "verify claim:",
    "is this claim supported",
    "kiểm chứng:",
    "xác minh nhận định",
    "analyze document",
    "phân tích tài liệu",
    "skin lesion",
    "phân tích ảnh",
)

_CARE_MANAGEMENT_KEYWORDS = (
    "đặt lịch",
    "hủy lịch",
    "đổi lịch",
    "lịch hẹn",
    "book appointment",
    "reschedule",
    "cancel appointment",
    "nhắc lịch",
    "triage",
    "bmi",
    "check availability",
    "tìm bác sĩ",
)


class UnifiedState(BaseModel):
    """Shared state across the unified LangGraph multi-agent supervisor."""

    request: AgentRequest
    actor_token: str | None = None
    lane: LaneName = "consultation_support"
    specialists_used: list[str] = Field(default_factory=list)
    answer: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    skin_analysis: dict[str, Any] | None = None
    requires_confirmation: bool = False
    confirmation_id: str | None = None
    requires_clinician_review: bool = False
    escalated: bool = False
    escalation_reason: str | None = None
    status: str = "completed"
    execution_trace: list[dict[str, Any]] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    abstention_reasons: list[str] = Field(default_factory=list)
    structured_data: dict[str, Any] = Field(default_factory=dict)


def _classify_lane(request: AgentRequest, policy_engine: ClinicalPolicyEngine) -> tuple[LaneName, str | None]:
    if EmergencyPolicy.detect(ChatRequest(message=request.message)):
        return "emergency", "emergency"
    preflight_risk = policy_engine.preflight(request)
    if preflight_risk == "emergency":
        return "emergency", "emergency"
    if preflight_risk == "patient_context_blocked":
        return "emergency", "patient_context_blocked"

    if request.image_uri or request.image_uris or request.document_id or request.claim_text:
        return "healthcare_analysis", None

    normalized = unicodedata.normalize("NFC", request.message).casefold()
    if any(term in normalized for term in _ANALYSIS_KEYWORDS):
        return "healthcare_analysis", None

    if (
        request.purpose == "appointment_booking"
        or request.booking_proposal_id is not None
        or any(term in normalized for term in _CARE_MANAGEMENT_KEYWORDS)
    ):
        return "care_management", None

    return "consultation_support", None


def _copy_run_agent_result(result: Any, lane: LaneName) -> dict[str, Any]:
    skin_analysis = getattr(result, "skin_analysis", None)
    if isinstance(skin_analysis, dict):
        # Preserve clinical release hold invariant unconditionally.
        skin_analysis = {**skin_analysis, "release": "BLOCKED", "requires_review": True}
    return {
        "lane": lane,
        "specialists_used": list(getattr(result, "specialists_used", []) or []),
        "answer": getattr(result, "answer", ""),
        "citations": [
            c.model_dump() if hasattr(c, "model_dump") else dict(c)
            for c in (getattr(result, "citations", []) or [])
        ],
        "skin_analysis": skin_analysis,
        "requires_confirmation": False,
        "confirmation_id": None,
        "requires_clinician_review": bool(getattr(result, "requires_clinician_review", False))
        or (skin_analysis is not None),
        "escalated": bool(getattr(result, "escalated", False)),
        "escalation_reason": getattr(result, "escalation_reason", None),
        "status": getattr(result, "status", "completed"),
    }


def build_unified_supervisor_graph(
    *,
    run_agent: RunAgent,
    care_workflow: ConversationWorkflow | None = None,
    policy_engine: ClinicalPolicyEngine | None = None,
):
    """Compile a unified LangGraph supervisor across Analysis, Consultation, and Care Management."""
    engine = policy_engine or ClinicalPolicyEngine()

    def preflight_and_route(state: UnifiedState) -> dict[str, Any]:
        t0 = time.perf_counter()
        lane, risk_reason = _classify_lane(state.request, engine)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if risk_reason is not None:
            return {
                "lane": "emergency",
                "escalation_reason": risk_reason,
                "escalated": True,
                "requires_clinician_review": True,
                "status": "refused",
                "abstention_reasons": [f"SAFETY_PREFLIGHT_{risk_reason.upper()}"],
                "execution_trace": [
                    {
                        "step": "preflight_and_route",
                        "tool": "safety_preflight",
                        "status": "refused",
                        "latency_ms": elapsed_ms,
                    }
                ],
            }
        return {
            "lane": lane,
            "execution_trace": [
                {
                    "step": "preflight_and_route",
                    "tool": f"lane:{lane}",
                    "status": "ok",
                    "latency_ms": elapsed_ms,
                }
            ],
        }

    def route_lane(state: UnifiedState) -> str:
        if state.lane == "emergency":
            return "emergency_exit"
        if state.lane == "healthcare_analysis":
            return "healthcare_analysis_lane"
        if state.lane == "care_management":
            return "care_management_lane"
        return "consultation_support_lane"

    def emergency_exit(state: UnifiedState) -> dict[str, Any]:
        is_emergency = state.escalation_reason == "emergency"
        trace = list(state.execution_trace)
        trace.append(
            {
                "step": "emergency_exit",
                "tool": "safety_preflight",
                "status": "refused",
                "latency_ms": 0.0,
            }
        )
        return {
            "lane": "emergency",
            "specialists_used": ["safety_preflight"],
            "answer": (
                "If this may be an emergency, seek immediate in-person medical help or local emergency services."
                if is_emergency
                else "I cannot use patient-specific information in this workflow. Please contact a qualified clinician."
            ),
            "escalated": True,
            "escalation_reason": (
                "Urgent in-person assessment is needed."
                if is_emergency
                else "A qualified clinician must review this request."
            ),
            "requires_clinician_review": True,
            "status": "refused",
            "execution_trace": trace,
        }

    def healthcare_analysis_lane(state: UnifiedState) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = run_agent.execute(state.request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        payload = _copy_run_agent_result(result, "healthcare_analysis")
        trace = list(state.execution_trace)
        trace.append(
            {
                "step": "healthcare_analysis_lane",
                "tool": ",".join(payload["specialists_used"]) or "run_agent",
                "status": payload["status"],
                "latency_ms": elapsed_ms,
            }
        )
        reasons = list(state.abstention_reasons)
        if payload["skin_analysis"]:
            reasons.append("CLINICAL_RELEASE_BLOCKED")
        payload["execution_trace"] = trace
        payload["abstention_reasons"] = reasons
        return payload

    def consultation_support_lane(state: UnifiedState) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = run_agent.execute(state.request)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        payload = _copy_run_agent_result(result, "consultation_support")
        trace = list(state.execution_trace)
        trace.append(
            {
                "step": "consultation_support_lane",
                "tool": ",".join(payload["specialists_used"]) or "rag",
                "status": payload["status"],
                "latency_ms": elapsed_ms,
            }
        )
        reasons = list(state.abstention_reasons)
        if not payload["citations"] and payload["status"] != "completed":
            reasons.append("INSUFFICIENT_EVIDENCE")
        payload["execution_trace"] = trace
        payload["abstention_reasons"] = reasons
        return payload

    def care_management_lane(state: UnifiedState) -> dict[str, Any]:
        t0 = time.perf_counter()
        trace = list(state.execution_trace)
        if care_workflow is not None and state.actor_token:
            actor = Actor(
                subject=state.request.user_id or "anonymous",
                role=next(iter(state.request.roles), "customer"),
            )
            chat_resp = care_workflow.chat(
                ChatRequest(
                    message=state.request.message,
                    conversation_id=state.request.conversation_id,
                ),
                actor,
                state.actor_token,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            trace.append(
                {
                    "step": "care_management_lane",
                    "tool": chat_resp.agent,
                    "status": chat_resp.status,
                    "latency_ms": elapsed_ms,
                }
            )
            return {
                "lane": "care_management",
                "specialists_used": [chat_resp.agent],
                "answer": chat_resp.message,
                "requires_confirmation": bool(chat_resp.requires_confirmation),
                "confirmation_id": chat_resp.confirmation_id,
                "escalated": chat_resp.status == "escalated",
                "status": chat_resp.status,
                "execution_trace": trace,
                "structured_data": dict(chat_resp.structured_data or {}),
            }

        # When Care Management Core gateway token is absent, delegate read-only
        # booking/availability discovery to RunAgent if appointments:read is scoped,
        # otherwise return structured guidance without bypassing confirmation.
        if "appointments:read" in state.request.scopes:
            result = run_agent.execute(state.request)
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            payload = _copy_run_agent_result(result, "care_management")
            trace.append(
                {
                    "step": "care_management_lane",
                    "tool": ",".join(payload["specialists_used"]) or "care_read",
                    "status": payload["status"],
                    "latency_ms": elapsed_ms,
                }
            )
            payload["execution_trace"] = trace
            return payload
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        trace.append(
            {
                "step": "care_management_lane",
                "tool": "care_management_supervisor",
                "status": "needs_information",
                "latency_ms": elapsed_ms,
            }
        )
        return {
            "lane": "care_management",
            "specialists_used": ["care_management_supervisor"],
            "answer": (
                "Vui lòng sử dụng luồng đặt lịch hoặc cung cấp ngữ cảnh phiên đăng nhập để kiểm tra lịch trống "
                "và xác nhận thao tác đặt/hủy lịch hẹn."
            ),
            "requires_confirmation": False,
            "status": "needs_information",
            "execution_trace": trace,
            "abstention_reasons": ["AUTH_SESSION_REQUIRED_FOR_BOOKING"],
            "structured_data": {"suggested_actions": ["search_doctors", "get_available_slots", "triage_patient"]},
        }

    def synthesize_and_audit(state: UnifiedState) -> dict[str, Any]:
        total_ms = round(sum(float(step.get("latency_ms", 0.0)) for step in state.execution_trace), 2)
        return {
            "total_latency_ms": total_ms,
            "structured_data": {
                **state.structured_data,
                "lane": state.lane,
                "specialists_used": state.specialists_used,
                "total_latency_ms": total_ms,
                "workflow_id": str(uuid4()),
            },
        }

    graph = StateGraph(UnifiedState)
    graph.add_node("preflight_and_route", preflight_and_route)
    graph.add_node("emergency_exit", emergency_exit)
    graph.add_node("healthcare_analysis_lane", healthcare_analysis_lane)
    graph.add_node("consultation_support_lane", consultation_support_lane)
    graph.add_node("care_management_lane", care_management_lane)
    graph.add_node("synthesize_and_audit", synthesize_and_audit)

    graph.add_edge(START, "preflight_and_route")
    graph.add_conditional_edges(
        "preflight_and_route",
        route_lane,
        {
            "emergency_exit": "emergency_exit",
            "healthcare_analysis_lane": "healthcare_analysis_lane",
            "consultation_support_lane": "consultation_support_lane",
            "care_management_lane": "care_management_lane",
        },
    )
    graph.add_edge("emergency_exit", "synthesize_and_audit")
    graph.add_edge("healthcare_analysis_lane", "synthesize_and_audit")
    graph.add_edge("consultation_support_lane", "synthesize_and_audit")
    graph.add_edge("care_management_lane", "synthesize_and_audit")
    graph.add_edge("synthesize_and_audit", END)
    return graph.compile()
