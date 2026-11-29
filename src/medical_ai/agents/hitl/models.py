from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class ReviewStatus(StrEnum):
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    RESUMING = "resuming"
    COMPLETED = "completed"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in {
            ReviewStatus.COMPLETED,
            ReviewStatus.REJECTED,
            ReviewStatus.EXPIRED,
            ReviewStatus.CANCELLED,
        }


@dataclass(frozen=True, slots=True)
class EvidenceRevision:
    document_id: str
    document_version: str
    approval_revision: int


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    review_id: str
    thread_id: str
    tenant_id: str
    subject_id: str
    request_id: str
    request_hash: str
    evidence_digest: str
    evidence: tuple[EvidenceRevision, ...]
    required_role: str
    required_scope: str
    status: ReviewStatus
    revision: int
    token_hash: str
    token_expires_at: datetime
    created_at: datetime
    updated_at: datetime
    assigned_reviewer_id: str | None = None
    decision_actor_id: str | None = None
    reason_code: str | None = None
    token_consumed_at: datetime | None = None
    policy_version: str = "agent-review-v1"


@dataclass(frozen=True, slots=True)
class PauseResult:
    review: ReviewRecord
    resume_token: str = field(repr=False)


class ReviewError(Exception):
    """Base error with a stable, non-sensitive API code."""

    code = "review_error"


class ReviewNotFound(ReviewError):
    code = "review_not_found"


class ReviewAuthorizationDenied(ReviewError):
    code = "review_authorization_denied"


class ReviewConflict(ReviewError):
    code = "review_conflict"


class ResumeTokenInvalid(ReviewError):
    code = "resume_token_invalid"


class ReviewPolicyDenied(ReviewError):
    code = "review_policy_denied"
