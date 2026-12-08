from __future__ import annotations

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    image_path: str | None = Field(default=None, description="Optional image URI/path for ML inference")
    document_id: str | None = Field(default=None, description="Optional governed document identifier")
    claim_text: str | None = Field(default=None, min_length=1, max_length=4000)
    patient_id: str | None = Field(default=None, min_length=1, max_length=128)
    purpose: str | None = Field(default=None, min_length=1, max_length=64)
    specialty_query: str | None = Field(default=None, min_length=1, max_length=128)
    specialty_id: str | None = Field(default=None, min_length=1, max_length=128)
    doctor_id: str | None = Field(default=None, min_length=1, max_length=128)
    appointment_date: str | None = Field(default=None, min_length=10, max_length=10)
    slot_id: str | None = Field(default=None, min_length=1, max_length=128)
    booking_proposal_id: str | None = Field(default=None, min_length=16, max_length=256)
    tenant_id: str = Field(default="default", min_length=1)
    user_id: str | None = None
    request_id: str | None = None
    conversation_id: str | None = Field(default=None, min_length=16, max_length=128, pattern=r"^[A-Za-z0-9_-]+$")
    rag_document_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)
    max_retrieval_attempts: int = Field(default=1, ge=1, le=2)


class AgentRunResponse(BaseModel):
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
