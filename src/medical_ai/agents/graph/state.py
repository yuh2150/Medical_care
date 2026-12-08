from __future__ import annotations

from hashlib import sha256
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from medical_ai.agents.domain.models import (
    AgentRequest,
    AgentResponse,
    AuthorizationDecision,
    CitationReference,
    ClinicalSafetyState,
    EvidenceReference,
    PlanStep,
    ToolResult,
)


class AgentState(BaseModel):
    """Ephemeral supervisor state; only ``safe_checkpoint`` may be persisted."""

    request: AgentRequest
    workflow_id: str = Field(default_factory=lambda: str(uuid4()))
    thread_id: str = Field(default_factory=lambda: str(uuid4()))
    intents: list[Literal[
        "rag", "web_search", "ml_inference", "document", "fhir", "claim_verification",
        "patient", "booking", "booking_status", "knowledge_graph",
    ]] = Field(default_factory=list)
    intent: Literal[
        "rag", "web_search", "ml_inference", "document", "fhir", "claim_verification",
        "patient", "booking", "booking_status", "knowledge_graph", "multi",
    ] | None = None
    plan: list[PlanStep] = Field(default_factory=list)
    step_index: int = 0
    selected_tool: str | None = None
    authorization: list[AuthorizationDecision] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    citations: list[CitationReference] = Field(default_factory=list)
    safety: ClinicalSafetyState = Field(default_factory=ClinicalSafetyState)
    response: AgentResponse | None = None
    tools_called: list[str] = Field(default_factory=list)
    step_count: int = 0
    policy_decisions: list[str] = Field(default_factory=list)
    evidence_refs: list[EvidenceReference] = Field(default_factory=list)
    status: Literal["running", "verifying", "pending_review", "completed", "refused", "failed"] = "running"
    error_code: str | None = None
    policy_revision: str = "supervisor-v1"
    deadline_monotonic: float = Field(default=0.0, exclude=True)

    def safe_checkpoint(self) -> dict[str, object]:
        """Return the only allowlisted representation suitable for persistence."""
        return {
            "workflow_id": self.workflow_id,
            "thread_id": self.thread_id,
            "tenant_hash": sha256(self.request.tenant_id.encode()).hexdigest(),
            "subject_hash": sha256((self.request.user_id or "service").encode()).hexdigest(),
            "request_hash": sha256(self.request.message.encode()).hexdigest(),
            "intent": self.intent,
            "plan": [step.specialist for step in self.plan],
            "step_index": self.step_index,
            "tool_result_refs": [
                {"tool": item.tool_name, "status": item.status, "error_code": item.error_code}
                for item in self.tool_results
            ],
            "evidence_refs": [item.model_dump() for item in self.evidence_refs],
            "status": self.status,
            "policy_revision": self.policy_revision,
        }
