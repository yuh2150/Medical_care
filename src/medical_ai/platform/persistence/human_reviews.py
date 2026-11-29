from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import DateTime, Integer, String, Text, create_engine, func, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from medical_ai.agents.hitl.models import EvidenceRevision, ReviewRecord, ReviewStatus


class ReviewBase(DeclarativeBase):
    pass


class HumanReviewRow(ReviewBase):
    __tablename__ = "agent_human_reviews"

    review_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    thread_id: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    subject_id: Mapped[str] = mapped_column(String(255), nullable=False)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    request_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_json: Mapped[str] = mapped_column(Text(), nullable=False)
    required_role: Mapped[str] = mapped_column(String(64), nullable=False)
    required_scope: Mapped[str] = mapped_column(String(64), nullable=False)
    assigned_reviewer_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    token_expires_at: Mapped[datetime] = mapped_column(DateTime(), nullable=False)
    token_consumed_at: Mapped[datetime | None] = mapped_column(DateTime(), nullable=True)
    decision_actor_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    reason_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(), nullable=False)


class HumanReviewAuditRow(ReviewBase):
    __tablename__ = "agent_human_review_audit"

    audit_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    review_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor_id: Mapped[str] = mapped_column(String(255), nullable=False)
    transition: Mapped[str] = mapped_column(String(64), nullable=False)
    reason_code: Mapped[str] = mapped_column(String(128), nullable=False)
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(), nullable=False)


class HumanReviewRepository:
    """Transactional review state and append-only audit; no request body is stored."""

    def __init__(self, database_url: str, *, engine=None) -> None:
        self._engine = engine or create_engine(database_url, pool_pre_ping=True)
        self._sessions = sessionmaker(bind=self._engine, expire_on_commit=False)

    def create_schema(self) -> None:
        ReviewBase.metadata.create_all(self._engine)

    def create(self, record: ReviewRecord, *, audit_id: str) -> ReviewRecord:
        with self._sessions.begin() as session:
            session.add(_to_row(record))
            _audit(session, record, audit_id=audit_id, actor_id=record.subject_id,
                   transition="running_to_pending_review", reason_code="policy_review_required")
        return record

    def get(self, *, review_id: str, tenant_id: str) -> ReviewRecord | None:
        with self._sessions() as session:
            row = session.get(HumanReviewRow, review_id)
            return _to_record(row) if row is not None and row.tenant_id == tenant_id else None

    def count_pending(self) -> int:
        with self._sessions() as session:
            return int(session.scalar(
                select(func.count()).select_from(HumanReviewRow).where(
                    HumanReviewRow.status == ReviewStatus.PENDING_REVIEW.value
                )
            ) or 0)

    def mutate(
        self,
        *,
        review_id: str,
        tenant_id: str,
        expected_statuses: set[ReviewStatus],
        expected_revision: int,
        mutate: Callable[[HumanReviewRow, datetime], None],
        audit_id: str,
        actor_id: str,
        transition: str,
        reason_code: str,
    ) -> ReviewRecord | None:
        with self._sessions.begin() as session:
            row = session.get(HumanReviewRow, review_id)
            if (
                row is None
                or row.tenant_id != tenant_id
                or ReviewStatus(row.status) not in expected_statuses
                or row.revision != expected_revision
            ):
                return None
            session.expunge(row)
            now = datetime.now(UTC).replace(tzinfo=None)
            mutate(row, now)
            previous_revision = row.revision
            previous_statuses = [status.value for status in expected_statuses]
            row.revision = previous_revision + 1
            row.updated_at = now
            result = session.execute(
                update(HumanReviewRow)
                .where(
                    HumanReviewRow.review_id == review_id,
                    HumanReviewRow.tenant_id == tenant_id,
                    HumanReviewRow.status.in_(previous_statuses),
                    HumanReviewRow.revision == previous_revision,
                )
                .values(
                    status=row.status,
                    revision=row.revision,
                    updated_at=row.updated_at,
                    token_consumed_at=row.token_consumed_at,
                    decision_actor_id=row.decision_actor_id,
                    reason_code=row.reason_code,
                )
            )
            if result.rowcount != 1:
                return None
            record = _to_record(row)
            _audit(session, record, audit_id=audit_id, actor_id=actor_id,
                   transition=transition, reason_code=reason_code)
            return record

    def list_audit(self, *, review_id: str, tenant_id: str) -> list[dict[str, str]]:
        with self._sessions() as session:
            rows = session.scalars(
                select(HumanReviewAuditRow)
                .where(HumanReviewAuditRow.review_id == review_id, HumanReviewAuditRow.tenant_id == tenant_id)
                .order_by(HumanReviewAuditRow.occurred_at, HumanReviewAuditRow.audit_id)
            ).all()
            return [
                {
                    "actor_id": row.actor_id,
                    "transition": row.transition,
                    "reason_code": row.reason_code,
                    "policy_version": row.policy_version,
                    "occurred_at": row.occurred_at.isoformat(),
                }
                for row in rows
            ]


def _to_row(record: ReviewRecord) -> HumanReviewRow:
    evidence = [
        {"document_id": item.document_id, "document_version": item.document_version,
         "approval_revision": item.approval_revision}
        for item in record.evidence
    ]
    return HumanReviewRow(
        review_id=record.review_id, thread_id=record.thread_id, tenant_id=record.tenant_id,
        subject_id=record.subject_id, request_id=record.request_id, request_hash=record.request_hash,
        evidence_digest=record.evidence_digest, evidence_json=json.dumps(evidence, sort_keys=True),
        required_role=record.required_role, required_scope=record.required_scope,
        assigned_reviewer_id=record.assigned_reviewer_id, status=record.status.value,
        revision=record.revision, token_hash=record.token_hash,
        token_expires_at=_naive(record.token_expires_at), token_consumed_at=_naive(record.token_consumed_at),
        decision_actor_id=record.decision_actor_id, reason_code=record.reason_code,
        policy_version=record.policy_version, created_at=_naive(record.created_at), updated_at=_naive(record.updated_at),
    )


def _to_record(row: HumanReviewRow) -> ReviewRecord:
    evidence = tuple(EvidenceRevision(**item) for item in json.loads(row.evidence_json))
    return ReviewRecord(
        review_id=row.review_id, thread_id=row.thread_id, tenant_id=row.tenant_id,
        subject_id=row.subject_id, request_id=row.request_id, request_hash=row.request_hash,
        evidence_digest=row.evidence_digest, evidence=evidence, required_role=row.required_role,
        required_scope=row.required_scope, assigned_reviewer_id=row.assigned_reviewer_id,
        status=ReviewStatus(row.status), revision=row.revision, token_hash=row.token_hash,
        token_expires_at=_aware(row.token_expires_at), token_consumed_at=_aware(row.token_consumed_at),
        decision_actor_id=row.decision_actor_id, reason_code=row.reason_code,
        policy_version=row.policy_version, created_at=_aware(row.created_at), updated_at=_aware(row.updated_at),
    )


def _audit(
    session: Session,
    record: ReviewRecord,
    *,
    audit_id: str,
    actor_id: str,
    transition: str,
    reason_code: str,
) -> None:
    session.add(HumanReviewAuditRow(
        audit_id=audit_id, review_id=record.review_id, tenant_id=record.tenant_id,
        actor_id=actor_id, transition=transition, reason_code=reason_code,
        policy_version=record.policy_version, occurred_at=datetime.now(UTC).replace(tzinfo=None),
    ))


def _naive(value: datetime | None) -> datetime | None:
    return value.astimezone(UTC).replace(tzinfo=None) if value is not None else None


def _aware(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value
