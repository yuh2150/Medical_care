from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import uuid4

from medical_ai.agents.hitl.metrics import (
    PENDING_REVIEWS,
    RESUME_FAILURES,
    REVIEW_AUTHORIZATION_DENIAL,
    REVIEW_EXPIRY,
)
from medical_ai.agents.hitl.models import (
    EvidenceRevision,
    PauseResult,
    ResumeTokenInvalid,
    ReviewAuthorizationDenied,
    ReviewConflict,
    ReviewNotFound,
    ReviewPolicyDenied,
    ReviewRecord,
    ReviewStatus,
)

PolicyValidator = Callable[[ReviewRecord], tuple[bool, str]]


class ReviewRepository(Protocol):
    def create(self, record: ReviewRecord, *, audit_id: str) -> ReviewRecord: ...

    def get(self, *, review_id: str, tenant_id: str) -> ReviewRecord | None: ...

    def count_pending(self) -> int: ...

    def mutate(self, **kwargs) -> ReviewRecord | None: ...


class ReviewCheckpointer(Protocol):
    def setup(self) -> None: ...

    def pause(self, *, thread_id: str, state: dict) -> None: ...

    def resume(self, *, thread_id: str) -> None: ...

    def checkpoint_values(self, *, thread_id: str) -> dict: ...


class HumanReviewService:
    """Coordinates DB CAS and a PHI-free durable LangGraph checkpoint."""

    def __init__(
        self,
        *,
        repository: ReviewRepository,
        checkpointer: ReviewCheckpointer,
        policy_validator: PolicyValidator,
        token_ttl: timedelta = timedelta(minutes=30),
    ) -> None:
        self._repository = repository
        self._checkpointer = checkpointer
        self._policy_validator = policy_validator
        self._token_ttl = token_ttl

    def setup(self) -> None:
        self._checkpointer.setup()
        PENDING_REVIEWS.set(self._repository.count_pending())

    def pause(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        request_id: str,
        request_fingerprint: str,
        evidence: tuple[EvidenceRevision, ...] = (),
        assigned_reviewer_id: str | None = None,
        required_role: str = "clinician_reviewer",
        required_scope: str = "agents:review",
        hard_policy_denied: bool = False,
    ) -> PauseResult:
        if hard_policy_denied:
            raise ReviewPolicyDenied("Hard privacy and safety denials cannot create a review")
        now = datetime.now(UTC)
        review_id, thread_id, token = str(uuid4()), str(uuid4()), secrets.token_urlsafe(32)
        request_hash = _digest(request_fingerprint)
        evidence_digest = _digest(json.dumps([
            [item.document_id, item.document_version, item.approval_revision] for item in evidence
        ], separators=(",", ":"), sort_keys=True))
        record = ReviewRecord(
            review_id=review_id, thread_id=thread_id, tenant_id=tenant_id, subject_id=subject_id,
            request_id=request_id, request_hash=request_hash, evidence_digest=evidence_digest,
            evidence=evidence, required_role=required_role, required_scope=required_scope,
            assigned_reviewer_id=assigned_reviewer_id, status=ReviewStatus.PENDING_REVIEW,
            revision=1, token_hash=_digest(token), token_expires_at=now + self._token_ttl,
            created_at=now, updated_at=now,
        )
        state = {
            "review_id": review_id, "tenant_hash": _digest(tenant_id),
            "subject_hash": _digest(subject_id), "request_hash": request_hash,
            "evidence_digest": evidence_digest, "expected_revision": 1, "phase": "pending_review",
        }
        self._checkpointer.pause(thread_id=thread_id, state=state)
        self._repository.create(record, audit_id=str(uuid4()))
        PENDING_REVIEWS.inc()
        return PauseResult(review=record, resume_token=token)

    def get(self, *, review_id: str, tenant_id: str) -> ReviewRecord:
        record = self._repository.get(review_id=review_id, tenant_id=tenant_id)
        if record is None:
            raise ReviewNotFound
        if record.status == ReviewStatus.PENDING_REVIEW and record.token_expires_at <= datetime.now(UTC):
            expired = self._transition(
                record=record, status=ReviewStatus.EXPIRED, actor_id="system",
                transition="pending_review_to_expired", reason_code="token_expired",
            )
            PENDING_REVIEWS.dec()
            REVIEW_EXPIRY.inc()
            return expired
        return record

    def approve(
        self,
        *,
        review_id: str,
        tenant_id: str,
        actor_id: str,
        roles: set[str],
        scopes: set[str],
        resume_token: str,
        expected_revision: int,
        reason_code: str,
    ) -> ReviewRecord:
        record = self.get(review_id=review_id, tenant_id=tenant_id)
        self._authorize(record, actor_id=actor_id, roles=roles, scopes=scopes)
        if record.status != ReviewStatus.PENDING_REVIEW or record.revision != expected_revision:
            raise ReviewConflict("Review is no longer pending")
        if record.token_consumed_at is not None or not hmac.compare_digest(record.token_hash, _digest(resume_token)):
            raise ResumeTokenInvalid
        if record.token_expires_at <= datetime.now(UTC):
            raise ReviewConflict("Review has expired")

        def approve(row, now):
            row.status = ReviewStatus.APPROVED.value
            row.token_consumed_at = now
            row.decision_actor_id = actor_id
            row.reason_code = reason_code

        approved = self._repository.mutate(
            review_id=review_id, tenant_id=tenant_id, expected_statuses={ReviewStatus.PENDING_REVIEW},
            expected_revision=expected_revision, mutate=approve, audit_id=str(uuid4()), actor_id=actor_id,
            transition="pending_review_to_approved", reason_code=reason_code,
        )
        if approved is None:
            raise ReviewConflict("Concurrent review decision won")
        PENDING_REVIEWS.dec()
        allowed, policy_reason = self._policy_validator(approved)
        if not allowed:
            return self._transition(
                record=approved, status=ReviewStatus.CANCELLED, actor_id=actor_id,
                transition="approved_to_cancelled", reason_code=policy_reason,
            )
        resuming = self._transition(
            record=approved, status=ReviewStatus.RESUMING, actor_id=actor_id,
            transition="approved_to_resuming", reason_code="policy_revalidated",
        )
        try:
            self._checkpointer.resume(thread_id=resuming.thread_id)
        except Exception:
            RESUME_FAILURES.labels(reason="checkpoint_resume").inc()
            raise
        return self._transition(
            record=resuming, status=ReviewStatus.COMPLETED, actor_id=actor_id,
            transition="resuming_to_completed", reason_code="resume_completed",
        )

    def reject(
        self,
        *,
        review_id: str,
        tenant_id: str,
        actor_id: str,
        roles: set[str],
        scopes: set[str],
        expected_revision: int,
        reason_code: str,
    ) -> ReviewRecord:
        record = self.get(review_id=review_id, tenant_id=tenant_id)
        self._authorize(record, actor_id=actor_id, roles=roles, scopes=scopes)
        if record.status != ReviewStatus.PENDING_REVIEW or record.revision != expected_revision:
            raise ReviewConflict("Review is no longer pending")
        rejected = self._transition(record=record, status=ReviewStatus.REJECTED, actor_id=actor_id,
                                    transition="pending_review_to_rejected", reason_code=reason_code)
        PENDING_REVIEWS.dec()
        return rejected

    def retry_interrupted(
        self,
        *,
        review_id: str,
        tenant_id: str,
        actor_id: str,
        roles: set[str],
        scopes: set[str],
    ) -> ReviewRecord:
        """Explicit crash recovery; never called automatically after restart."""
        record = self.get(review_id=review_id, tenant_id=tenant_id)
        self._authorize(record, actor_id=actor_id, roles=roles, scopes=scopes)
        if record.status not in {ReviewStatus.APPROVED, ReviewStatus.RESUMING}:
            raise ReviewConflict("Only an approved interrupted resume can be retried")
        allowed, reason = self._policy_validator(record)
        if not allowed:
            return self._transition(record=record, status=ReviewStatus.CANCELLED, actor_id=actor_id,
                                    transition="approved_to_cancelled", reason_code=reason)
        resuming = record
        if record.status == ReviewStatus.APPROVED:
            resuming = self._transition(record=record, status=ReviewStatus.RESUMING, actor_id=actor_id,
                                        transition="approved_to_resuming", reason_code="explicit_retry")
        if self._checkpointer.checkpoint_values(thread_id=resuming.thread_id).get("phase") != "completed":
            try:
                self._checkpointer.resume(thread_id=resuming.thread_id)
            except Exception:
                RESUME_FAILURES.labels(reason="checkpoint_retry").inc()
                raise
        return self._transition(record=resuming, status=ReviewStatus.COMPLETED, actor_id=actor_id,
                                transition="resuming_to_completed", reason_code="resume_completed")

    def _transition(
        self,
        *,
        record: ReviewRecord,
        status: ReviewStatus,
        actor_id: str,
        transition: str,
        reason_code: str,
    ) -> ReviewRecord:
        def mutate(row, _now):
            row.status = status.value
            row.reason_code = reason_code
            if status.terminal:
                row.decision_actor_id = actor_id

        updated = self._repository.mutate(
            review_id=record.review_id, tenant_id=record.tenant_id,
            expected_statuses={record.status}, expected_revision=record.revision,
            mutate=mutate, audit_id=str(uuid4()), actor_id=actor_id,
            transition=transition, reason_code=reason_code,
        )
        if updated is None:
            raise ReviewConflict("Concurrent review transition won")
        return updated

    @staticmethod
    def _authorize(record: ReviewRecord, *, actor_id: str, roles: set[str], scopes: set[str]) -> None:
        if record.required_role not in roles or record.required_scope not in scopes:
            REVIEW_AUTHORIZATION_DENIAL.inc()
            raise ReviewAuthorizationDenied
        if record.assigned_reviewer_id and record.assigned_reviewer_id != actor_id:
            REVIEW_AUTHORIZATION_DENIAL.inc()
            raise ReviewAuthorizationDenied


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
