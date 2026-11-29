from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any
from uuid import UUID, uuid4

from medical_ai.agents.domain.models import AgentAuditEvent, AgentRequest, AgentResponse
from medical_ai.agents.graph.clinical_graph import build_clinical_graph
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.agents.tools.registry import ToolRegistry


class RunAgent:
    """Execute the graph and emit a minimal, PII-safe audit event."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        policy: ClinicalPolicy,
        policy_engine: ClinicalPolicyEngine | None = None,
        audit_sink: Callable[[AgentAuditEvent], None],
        review_pause: Callable[[AgentRequest, AgentState], tuple[str, str, str]] | None = None,
    ) -> None:
        self._policy_engine = policy_engine or ClinicalPolicyEngine()
        self._graph = build_clinical_graph(registry=registry, policy=policy, policy_engine=self._policy_engine)
        self._audit_sink = audit_sink
        self._review_pause = review_pause

    def execute(self, request: AgentRequest) -> AgentResponse:
        risk = self._policy_engine.preflight(request)
        if risk is not None:
            emergency = risk == "emergency"
            reason = "Urgent in-person assessment is needed." if emergency else "A qualified clinician must review this request."
            response = AgentResponse(
                answer=("If this may be an emergency, seek immediate in-person medical help or local emergency services."
                        if emergency else "I cannot use patient-specific information in this workflow. Please contact a qualified clinician."),
                citations=[], escalated=True, escalation_reason=reason,
                request_id=request.request_id, requires_clinician_review=True,
                workflow_id=str(uuid4()), status="refused",
            )
            self._audit_sink(AgentAuditEvent(request_id=self._audit_id(request.request_id),
                tools_called=[], authorization=[], citations=[], escalated=True,
                outcome="escalated", tool_count=0))
            return response
        initial_state = AgentState(
            request=request,
            deadline_monotonic=time.monotonic() + request.workflow_timeout_seconds,
        )
        final_state = AgentState.model_validate(self._graph.invoke(initial_state.model_dump()))
        if final_state.response is None:
            raise RuntimeError("Clinical graph completed without a response")
        if final_state.response.requires_clinician_review and self._review_pause is not None:
            review_id, resume_token, status = self._review_pause(request, final_state)
            final_state.response = final_state.response.model_copy(update={
                "review_id": review_id,
                "resume_token": resume_token,
                "review_status": status,
                "status": "pending_review",
            })
        elif final_state.response.requires_clinician_review:
            final_state.response = final_state.response.model_copy(update={"status": "review_required"})
        outcome = "escalated" if final_state.safety.escalated else "completed"
        if final_state.tool_results and final_state.tool_results[-1].status == "rejected":
            outcome = "rejected"
        self._audit_sink(
            AgentAuditEvent(
                request_id=self._audit_id(request.request_id),
                tools_called=final_state.tools_called,
                authorization=final_state.authorization,
                citations=[citation.chunk_id for citation in final_state.citations],
                escalated=final_state.safety.escalated,
                outcome=outcome,
                tool_count=len(final_state.tools_called),
            )
        )
        return final_state.response

    @staticmethod
    def _audit_id(request_id: str) -> str:
        try:
            identifier = UUID(request_id)
            if identifier.version == 4:
                return identifier.hex
        except (ValueError, TypeError):
            pass
        return uuid4().hex


def audit_payload(event: AgentAuditEvent) -> dict[str, Any]:
    """Convert the audit event without request messages, user IDs, or raw tool payloads."""
    return event.model_dump(mode="json")
