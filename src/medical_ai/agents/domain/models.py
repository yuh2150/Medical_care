from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from medical_ai.agents.domain.skin_context import SkinContext


class AgentRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    tenant_id: str = "default"
    user_id: str | None = None
    roles: set[str] = Field(default_factory=set)
    scopes: set[str] = Field(default_factory=set)
    image_uri: str | None = None
    image_uris: list[str] = Field(default_factory=list, max_length=5)
    top_k: int = Field(default=3, ge=1, le=22)
    skin_context: SkinContext | None = None
    xai_method: str = Field(default="gradcam", pattern=r"^(none|gradcam|gradcam\+\+)$")
    document_id: str | None = None
    claim_text: str | None = Field(default=None, min_length=1, max_length=4000)
    patient_id: str | None = Field(default=None, min_length=1, max_length=128)
    purpose: str | None = Field(default=None, min_length=1, max_length=64)
    specialty_query: str | None = Field(default=None, min_length=1, max_length=128)
    specialty_id: str | None = Field(default=None, min_length=1, max_length=128)
    doctor_id: str | None = Field(default=None, min_length=1, max_length=128)
    appointment_date: str | None = Field(default=None, min_length=10, max_length=10)
    slot_id: str | None = Field(default=None, min_length=1, max_length=128)
    booking_proposal_id: str | None = Field(default=None, min_length=16, max_length=256)
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    max_steps: int = Field(default=8, ge=1, le=20)
    max_tool_calls: int = Field(default=8, ge=1, le=10)
    tool_timeout_seconds: float = Field(default=10.0, gt=0, le=60)
    retry_limit: int = Field(default=0, ge=0, le=2)
    workflow_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    conversation_id: str | None = Field(default=None, min_length=16, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    skin_evidence_candidates: list[str] = Field(default_factory=list, max_length=5)
    rag_document_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)
    max_retrieval_attempts: int = Field(default=1, ge=1, le=2)


class CitationReference(BaseModel):
    document_id: str
    chunk_id: str
    source_uri: str
    source_name: str
    score: float


class ToolResult(BaseModel):
    tool_name: str
    status: Literal["success", "rejected", "unavailable", "failed"]
    data: dict[str, Any] = Field(default_factory=dict)
    citations: list[CitationReference] = Field(default_factory=list)
    error_code: (
        Literal[
            "authorization_denied",
            "policy_denied",
            "timeout",
            "dependency_error",
            "insufficient_evidence",
            "invalid_evidence",
            "capability_unavailable",
            "execution_budget_exhausted",
            "invalid_request",
        ]
        | None
    ) = None
    attempts: int = Field(default=1, ge=1, le=3)


class PlanStep(BaseModel):
    specialist: str
    reason_code: str
    idempotent: bool = True


class EvidenceReference(BaseModel):
    document_id: str
    document_version: str
    approval_revision: int


class SpecialistContext(BaseModel):
    prior_results: list[ToolResult] = Field(default_factory=list)


class AuthorizationDecision(BaseModel):
    tool_name: str
    allowed: bool
    reason: str


class ClinicalSafetyState(BaseModel):
    escalated: bool = False
    reason: str | None = None


class AgentResponse(BaseModel):
    skin_analysis: dict | None = None
    answer: str
    citations: list[CitationReference] = Field(default_factory=list)
    escalated: bool
    escalation_reason: str | None = None
    request_id: str
    tools_used: list[str] = Field(default_factory=list)
    requires_clinician_review: bool = False
    review_id: str | None = None
    resume_token: str | None = Field(default=None, repr=False)
    review_status: str | None = None
    workflow_id: str | None = None
    status: str = "completed"
    steps_completed: int = 0
    specialists_used: list[str] = Field(default_factory=list)
    error_code: str | None = None
    evidence_refs: list[EvidenceReference] = Field(default_factory=list, exclude=True)


class AgentAuditEvent(BaseModel):
    request_id: str
    tools_called: list[str]
    authorization: list[AuthorizationDecision]
    citations: list[str]
    escalated: bool
    outcome: Literal["completed", "escalated", "rejected"]
    tool_count: int = 0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
