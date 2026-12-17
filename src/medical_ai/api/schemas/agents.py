from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from medical_ai.agents.domain.skin_context import SkinContext


class AgentRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=4000)
    image_path: str | None = Field(default=None, max_length=512, description="Optional image URI/path for ML inference")
    image_paths: list[str] = Field(default_factory=list, max_length=5)
    top_k: int = Field(default=3, ge=1, le=22)
    skin_context: SkinContext | None = None
    xai_method: str = Field(default="gradcam", pattern=r"^(none|gradcam|gradcam\+\+)$")
    document_id: str | None = Field(default=None, max_length=128, description="Optional governed document identifier")
    claim_text: str | None = Field(default=None, min_length=1, max_length=4000)
    patient_id: str | None = Field(default=None, min_length=1, max_length=128)
    purpose: str | None = Field(default=None, min_length=1, max_length=64)
    specialty_query: str | None = Field(default=None, min_length=1, max_length=128)
    specialty_id: str | None = Field(default=None, min_length=1, max_length=128)
    doctor_id: str | None = Field(default=None, min_length=1, max_length=128)
    appointment_date: str | None = Field(default=None, min_length=10, max_length=10, pattern=r"^\d{4}-\d{2}-\d{2}$")
    slot_id: str | None = Field(default=None, min_length=1, max_length=128)
    booking_proposal_id: str | None = Field(default=None, min_length=16, max_length=256)
    tenant_id: str = Field(default="default", min_length=1, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    request_id: str | None = Field(default=None, max_length=128)
    conversation_id: str | None = Field(default=None, min_length=16, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    rag_document_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)
    max_retrieval_attempts: int = Field(default=1, ge=1, le=2)


class AgentRunResponse(BaseModel):
    conversation_id: str | None = None
    skin_analysis: dict | None = None
    answer: str
    citations: list[dict] = Field(default_factory=list)
    escalated: bool
    escalation_reason: str | None = None
    request_id: str
    review_id: str | None = None
    resume_token: str | None = None
    review_status: str | None = None
    workflow_id: str | None = None
    status: str = "completed"
    steps_completed: int = 0
    specialists_used: list[str] = Field(default_factory=list)
    error_code: str | None = None


class UnifiedAgentResponse(BaseModel):
    conversation_id: str | None = None
    lane: str
    specialists_used: list[str] = Field(default_factory=list)
    answer: str
    citations: list[dict] = Field(default_factory=list)
    skin_analysis: dict | None = None
    requires_confirmation: bool = False
    confirmation_id: str | None = None
    requires_clinician_review: bool = False
    escalated: bool = False
    escalation_reason: str | None = None
    status: str = "completed"
    request_id: str
    execution_trace: list[dict] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    abstention_reasons: list[str] = Field(default_factory=list)
    structured_data: dict = Field(default_factory=dict)


class ReviewApproveRequest(BaseModel):
    tenant_id: str = Field(min_length=1)
    expected_revision: int = Field(ge=1)
    resume_token: str = Field(min_length=32, max_length=256)
    reason_code: str = Field(min_length=3, max_length=128)


class ReviewRejectRequest(BaseModel):
    tenant_id: str = Field(min_length=1)
    expected_revision: int = Field(ge=1)
    reason_code: str = Field(min_length=3, max_length=128)


class HumanReviewResponse(BaseModel):
    review_id: str
    status: str
    revision: int
    expires_at: str
    reason_code: str | None = None
