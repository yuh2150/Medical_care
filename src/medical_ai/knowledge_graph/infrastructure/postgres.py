"""Durable assertions, revision checks, audit and transactional projection outbox."""

import logging
from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, Column, DateTime, Integer, String, create_engine, or_, select
from sqlalchemy.orm import declarative_base, sessionmaker

from medical_ai.knowledge_graph.domain.models import Assertion, GraphScope, GraphSnapshot

Base = declarative_base()
logger = logging.getLogger(__name__)


class AssertionRow(Base):
    __tablename__ = "kg_assertions"
    tenant_id = Column(String(128), primary_key=True)
    assertion_id = Column(String(64), primary_key=True)
    document_id = Column(String(64), index=True, nullable=False)
    payload = Column(JSON, nullable=False)
    revision = Column(Integer, nullable=False, default=0)
    retired = Column(Boolean, default=False, nullable=False)


class AuditRow(Base):
    __tablename__ = "kg_assertion_audit"
    id = Column(Integer, primary_key=True)
    tenant_id = Column(String(128), nullable=False)
    assertion_id = Column(String(64), nullable=False)
    actor_id = Column(String(128), nullable=False)
    action = Column(String(32), nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class OutboxRow(Base):
    __tablename__ = "kg_projection_outbox"
    id = Column(Integer, primary_key=True)
    tenant_id = Column(String(128), nullable=False)
    document_id = Column(String(64), nullable=False)
    action = Column(String(32), nullable=False)
    delivered = Column(Boolean, default=False, nullable=False)
    attempts = Column(Integer, default=0, nullable=False)


class SnapshotRow(Base):
    __tablename__ = "kg_snapshots"
    tenant_id = Column(String(128), primary_key=True)
    snapshot_id = Column(String(128), primary_key=True)
    lane = Column(String(32), primary_key=True)
    payload = Column(JSON, nullable=False)
    members = Column(JSON, nullable=False)


class AssertionRepository:
    def __init__(self, url):
        self.engine = create_engine(url, pool_pre_ping=True)
        self.sessions = sessionmaker(bind=self.engine, expire_on_commit=False)

    def setup(self):
        Base.metadata.create_all(self.engine)

    def save_snapshot(self, snapshot: GraphSnapshot, assertion_ids):
        if snapshot.status not in {"building", "ready"} or snapshot.activation_revision != 0:
            raise PermissionError("Snapshot creation cannot activate or approve a serving graph")
        members = sorted(set(assertion_ids))
        if any(self.get(snapshot.scope.tenant_id, key) is None for key in members):
            raise ValueError("Orphan or cross-tenant snapshot member")
        key = (snapshot.scope.tenant_id, snapshot.scope.snapshot_id, snapshot.scope.lane)
        with self.sessions.begin() as session:
            old = session.get(SnapshotRow, key)
            payload = snapshot.model_dump(mode="json")
            if old:
                if (
                    GraphSnapshot.model_validate(old.payload).model_dump(mode="json") != payload
                    or old.members != members
                ):
                    raise ValueError("Immutable graph snapshot changed")
                return False
            session.add(
                SnapshotRow(tenant_id=key[0], snapshot_id=key[1], lane=key[2], payload=payload, members=members)
            )
        return True

    def lookup(self, *, scope, concept_ids):
        GraphScope.model_validate(scope.model_dump())
        if len(concept_ids) > 20:
            raise ValueError("Graph seed budget exceeded")
        with self.sessions() as session:
            snapshot = session.get(SnapshotRow, (scope.tenant_id, scope.snapshot_id, scope.lane))
            if snapshot is None or (scope.lane == "serving" and snapshot.payload["status"] != "active"):
                return []
            members = set(snapshot.members)
            frontier, seen, found = list(concept_ids), set(concept_ids), []
            for _hop in range(scope.max_hops):
                if not frontier or len(found) >= scope.limit:
                    break
                query = select(AssertionRow).where(
                    AssertionRow.tenant_id == scope.tenant_id,
                    AssertionRow.retired.is_(False),
                    AssertionRow.assertion_id.in_(members),
                    or_(
                        AssertionRow.payload["subject"]["concept_id"].as_string().in_(frontier),
                        AssertionRow.payload["object"]["concept_id"].as_string().in_(frontier),
                    ),
                )
                if scope.document_ids:
                    query = query.where(AssertionRow.document_id.in_(scope.document_ids))
                rows = session.scalars(query.order_by(AssertionRow.assertion_id).limit(100)).all()
                frontier = []
                for row in rows:
                    if row.assertion_id not in members:
                        continue
                    a = Assertion.model_validate(row.payload)
                    if scope.lane == "serving" and (a.review_status != "approved" or a.polarity != "ASSERTED"):
                        continue
                    if a.assertion_id not in found:
                        found.append(a.assertion_id)
                    for concept in (a.subject, a.object):
                        if concept.concept_id not in seen:
                            seen.add(concept.concept_id)
                            frontier.append(concept.concept_id)
                frontier = frontier[:20]
            return found[: scope.limit]

    def activate_snapshot(self, *, scope, expected_revision, actor_id, roles, scopes, evidence_valid):
        if scope.lane != "serving" or not actor_id or "graph_operator" not in roles or "kg:activate" not in scopes:
            raise PermissionError("Only an authorized operator can activate a serving snapshot")
        with self.sessions.begin() as session:
            row = session.get(SnapshotRow, (scope.tenant_id, scope.snapshot_id, scope.lane), with_for_update=True)
            if row is None:
                raise ValueError("Unknown snapshot")
            snapshot = GraphSnapshot.model_validate(row.payload)
            if snapshot.activation_revision != expected_revision or snapshot.status != "ready":
                raise ValueError("Snapshot activation revision conflict")
            if not row.members:
                raise PermissionError("Empty snapshot cannot be promoted as a clinical graph")
            for key in row.members:
                record = session.get(AssertionRow, (scope.tenant_id, key), with_for_update=True)
                if not record or record.retired:
                    raise PermissionError("Snapshot has retired evidence")
                a = Assertion.model_validate(record.payload)
                if (
                    a.review_status != "approved"
                    or not evidence_valid(a)
                    or any(c.linking_status != "VERIFIED" for c in (a.subject, a.object))
                ):
                    raise PermissionError("Independent assertion/source approvals and verified mappings required")
            activated = snapshot.model_copy(update={"status": "active", "activation_revision": expected_revision + 1})
            row.payload = activated.model_dump(mode="json")
            return activated

    def snapshot_active(self, scope, revision):
        with self.sessions() as session:
            row = session.get(SnapshotRow, (scope.tenant_id, scope.snapshot_id, scope.lane))
            return bool(
                row
                and scope.lane == "serving"
                and row.payload["status"] == "active"
                and row.payload["activation_revision"] == revision
            )

    def projection_scopes(self, tenant_id, lane):
        with self.sessions() as session:
            rows = session.scalars(
                select(SnapshotRow)
                .where(
                    SnapshotRow.tenant_id == tenant_id,
                    SnapshotRow.lane == lane,
                )
                .limit(21)
            ).all()
            if len(rows) > 20:
                raise RuntimeError("Projection snapshot budget exceeded; reconcile in a bounded operator job")
            snapshots = [GraphSnapshot.model_validate(row.payload) for row in rows]
            return [
                snapshot.scope
                for snapshot in snapshots
                if snapshot.status in ({"active"} if lane == "serving" else {"building", "ready"})
            ]

    def put(self, assertion):
        if assertion.review_status != "draft" or assertion.review_revision != 0:
            raise ValueError("Ingestion cannot grant assertion approval")
        key = (assertion.evidence.tenant_id, assertion.assertion_id)
        with self.sessions.begin() as session:
            old = session.get(AssertionRow, key)
            if old:
                stored = Assertion.model_validate(old.payload)
                if stored.model_copy(update={"review_status": "draft", "review_revision": 0}) != assertion:
                    raise ValueError("Immutable assertion identity changed")
                return False
            session.add(
                AssertionRow(
                    tenant_id=key[0],
                    assertion_id=key[1],
                    document_id=assertion.evidence.document_id,
                    payload=assertion.model_dump(mode="json"),
                    revision=0,
                )
            )
            session.add(OutboxRow(tenant_id=key[0], document_id=assertion.evidence.document_id, action="upsert"))
        return True

    def get(self, tenant_id, assertion_id):
        with self.sessions() as session:
            row = session.get(AssertionRow, (tenant_id, assertion_id))
            return Assertion.model_validate(row.payload) if row and not row.retired else None

    def get_in_snapshot(self, scope, assertion_id):
        """Projection IDs are hints; membership and current state remain authoritative here."""
        GraphScope.model_validate(scope.model_dump())
        with self.sessions() as session:
            snapshot = session.get(SnapshotRow, (scope.tenant_id, scope.snapshot_id, scope.lane))
            if (
                snapshot is None
                or assertion_id not in snapshot.members
                or (scope.lane == "serving" and snapshot.payload["status"] != "active")
            ):
                return None
            row = session.get(AssertionRow, (scope.tenant_id, assertion_id))
            if row is None or row.retired:
                return None
            assertion = Assertion.model_validate(row.payload)
            if scope.lane == "serving" and assertion.review_status != "approved":
                return None
            return assertion

    def opposed(self, scope, assertion):
        """Conservative review signal, never an automatic adjudication of medical truth."""
        with self.sessions() as session:
            snapshot = session.get(SnapshotRow, (scope.tenant_id, scope.snapshot_id, scope.lane))
            if snapshot is None:
                return []
            rows = session.scalars(
                select(AssertionRow)
                .where(
                    AssertionRow.tenant_id == scope.tenant_id,
                    AssertionRow.retired.is_(False),
                    AssertionRow.assertion_id.in_(snapshot.members),
                    AssertionRow.payload["subject"]["concept_id"].as_string() == assertion.subject.concept_id,
                    AssertionRow.payload["object"]["concept_id"].as_string() == assertion.object.concept_id,
                    AssertionRow.payload["predicate"].as_string() == assertion.predicate,
                    AssertionRow.payload["review_status"].as_string() == "approved",
                    AssertionRow.payload["polarity"].as_string() != assertion.polarity,
                )
                .limit(20)
            ).all()
            return [Assertion.model_validate(row.payload) for row in rows]

    def list(self, scope: GraphScope):
        with self.sessions() as session:
            rows = session.scalars(
                select(AssertionRow).where(AssertionRow.tenant_id == scope.tenant_id, AssertionRow.retired.is_(False))
            ).all()
            values = [Assertion.model_validate(row.payload) for row in rows]
            return [
                a
                for a in values
                if (not scope.document_ids or a.evidence.document_id in scope.document_ids)
                and (scope.lane == "draft_research" or a.review_status == "approved")
            ]

    def transition(self, *, tenant_id, assertion_id, expected_revision, action, actor_id, roles, evidence_valid):
        if action not in {"submit", "approve", "reject", "revoke"}:
            raise ValueError("Unknown assertion transition")
        with self.sessions.begin() as session:
            row = session.get(AssertionRow, (tenant_id, assertion_id), with_for_update=True)
            if not row or row.retired or row.revision != expected_revision:
                raise ValueError("Assertion revision conflict")
            assertion = Assertion.model_validate(row.payload)
            allowed = {
                "submit": ({"draft", "rejected"}, "pending_review"),
                "approve": ({"pending_review"}, "approved"),
                "reject": ({"pending_review"}, "rejected"),
                "revoke": ({"approved"}, "revoked"),
            }
            previous, status = allowed[action]
            if assertion.review_status not in previous or not actor_id:
                raise ValueError("Invalid assertion transition")
            if action != "submit":
                if (
                    "clinical_reviewer" not in roles
                    or actor_id == assertion.creator_id
                    or (action != "revoke" and not evidence_valid(assertion))
                ):
                    raise PermissionError("Independent reviewer and current approved source required")
                submitters = session.scalars(
                    select(AuditRow.actor_id).where(
                        AuditRow.tenant_id == tenant_id,
                        AuditRow.assertion_id == assertion_id,
                        AuditRow.action == "submit",
                    )
                ).all()
                if actor_id in submitters:
                    raise PermissionError("Submitter cannot adjudicate their own assertion")
                if action == "approve" and assertion.predicate == "CONTRAINDICATED_FOR":
                    endorsers = session.scalars(
                        select(AuditRow.actor_id).where(
                            AuditRow.tenant_id == tenant_id,
                            AuditRow.assertion_id == assertion_id,
                            AuditRow.action == "endorse",
                        )
                    ).all()
                    if actor_id in endorsers:
                        raise PermissionError("A second independent reviewer is required")
                    if not endorsers:
                        status, action = "pending_review", "endorse"
            elif "knowledge_manager" not in roles:
                raise PermissionError("Submission role required")
            row.revision += 1
            row.payload = assertion.model_copy(
                update={"review_status": status, "review_revision": row.revision}
            ).model_dump(mode="json")
            session.add(AuditRow(tenant_id=tenant_id, assertion_id=assertion_id, actor_id=actor_id, action=action))
            session.add(OutboxRow(tenant_id=tenant_id, document_id=row.document_id, action="refresh"))
            return Assertion.model_validate(row.payload)

    def retire_document(self, tenant_id, document_id):
        with self.sessions.begin() as session:
            rows = session.scalars(
                select(AssertionRow).where(AssertionRow.tenant_id == tenant_id, AssertionRow.document_id == document_id)
            ).all()
            for row in rows:
                row.retired = True
            session.add(OutboxRow(tenant_id=tenant_id, document_id=document_id, action="retire"))
            return len(rows)

    def drain(self, handler, *, tenant_id, limit=100):
        if not tenant_id or not 1 <= limit <= 100:
            raise ValueError("Invalid tenant or outbox processing budget")
        with self.sessions.begin() as session:
            rows = session.scalars(
                select(OutboxRow)
                .where(OutboxRow.tenant_id == tenant_id, OutboxRow.delivered.is_(False), OutboxRow.attempts < 3)
                .order_by(OutboxRow.id)
                .limit(limit)
                .with_for_update()
            ).all()
            delivered = 0
            for row in rows:
                row.attempts += 1
                try:
                    handler(row.action, row.document_id)
                    row.delivered = True
                    delivered += 1
                except Exception as exc:  # noqa: BLE001 - persist attempts for any external projection handler failure
                    logger.warning("Projection delivery failed: %s", type(exc).__name__)
                    continue
            return delivered
