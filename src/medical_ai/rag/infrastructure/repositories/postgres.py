from __future__ import annotations

import json
import uuid
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta

from sqlalchemy import DateTime, Integer, String, Text, create_engine, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from medical_ai.rag.application.ports import DocumentRepositoryPort
from medical_ai.rag.domain.models import ChunkRecord, ClinicalKnowledgeGovernance, DocumentRecord, IngestState

MAX_INGEST_ATTEMPTS = 3
INGEST_LEASE = timedelta(minutes=30)


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class RagBase(DeclarativeBase):
    pass


class RagDocumentRow(RagBase):
    __tablename__ = "rag_documents"

    document_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    source_name: Mapped[str] = mapped_column(String(512))
    source_hash: Mapped[str] = mapped_column(String(64), index=True)
    raw_uri: Mapped[str] = mapped_column(Text())
    normalized_uri: Mapped[str] = mapped_column(Text())
    parser_name: Mapped[str] = mapped_column(String(64))
    parser_version: Mapped[str] = mapped_column(String(128))
    embedding_model: Mapped[str] = mapped_column(String(256))
    chunker_version: Mapped[str] = mapped_column(String(128))
    governance_json: Mapped[str] = mapped_column(Text(), default="{}")


class RagChunkRow(RagBase):
    __tablename__ = "rag_chunks"

    chunk_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(36), index=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    text: Mapped[str] = mapped_column(Text())
    start_offset: Mapped[int] = mapped_column(Integer())
    end_offset: Mapped[int] = mapped_column(Integer())
    metadata_json: Mapped[str] = mapped_column(Text(), default="{}")


class RagIngestRow(RagBase):
    __tablename__ = "rag_ingestions"

    document_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    source_name: Mapped[str] = mapped_column(String(512))
    source_hash: Mapped[str] = mapped_column(String(64))
    pipeline_version: Mapped[str] = mapped_column(String(64))
    expected_current_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    attempt_count: Mapped[int] = mapped_column(Integer, default=0)
    run_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(), nullable=True)
    raw_uri: Mapped[str | None] = mapped_column(Text(), nullable=True)
    normalized_uri: Mapped[str | None] = mapped_column(Text(), nullable=True)
    expected_chunks: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(), default=_now)
    promotion_mode: Mapped[str] = mapped_column(String(16), default="auto")
    identity_kind: Mapped[str] = mapped_column(String(16), default="source")
    parent_document_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    expected_revision: Mapped[int | None] = mapped_column(Integer, nullable=True)


class RagSourceRow(RagBase):
    __tablename__ = "rag_sources"

    tenant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_name: Mapped[str] = mapped_column(String(512), primary_key=True)
    current_document_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    revision: Mapped[int] = mapped_column(Integer, default=0)


class RagRetirementRow(RagBase):
    __tablename__ = "rag_retirements"

    document_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    retired_at: Mapped[datetime] = mapped_column(DateTime())
    actor_id: Mapped[str] = mapped_column(String(255))
    reason_code: Mapped[str] = mapped_column(String(64))


class RagManagedDeletionRow(RagBase):
    __tablename__ = "rag_managed_deletions"

    # Uploads can be deleted before rag_documents exists. No document FK here.
    document_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    deleted_at: Mapped[datetime] = mapped_column(DateTime())
    actor_id: Mapped[str] = mapped_column(String(255))


class RagLifecycleAuditRow(RagBase):
    __tablename__ = "rag_lifecycle_audit"

    audit_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    document_id: Mapped[str] = mapped_column(String(36), index=True)
    action: Mapped[str] = mapped_column(String(32))
    actor_id: Mapped[str] = mapped_column(String(255))
    occurred_at: Mapped[datetime] = mapped_column(DateTime())
    detail_code: Mapped[str] = mapped_column(String(64))


class RagGovernanceAuditRow(RagBase):
    __tablename__ = "rag_governance_audit"

    audit_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(64), index=True)
    document_id: Mapped[str] = mapped_column(String(36), index=True)
    document_version: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(32))
    actor_id: Mapped[str] = mapped_column(String(255))
    reason_code: Mapped[str] = mapped_column(String(128))
    policy_version: Mapped[str] = mapped_column(String(64))
    from_status: Mapped[str] = mapped_column(String(32))
    to_status: Mapped[str] = mapped_column(String(32))
    revision: Mapped[int] = mapped_column(Integer())
    occurred_at: Mapped[datetime] = mapped_column(DateTime())


class PostgresDocumentRepository(DocumentRepositoryPort):
    """SQLAlchemy repository backed by PostgreSQL in production.

    The schema also works with SQLite in deterministic adapter tests; production
    wiring receives the canonical PostgreSQL URL from ``ApplicationSettings``.
    """

    def __init__(self, database_url: str, *, engine=None) -> None:
        self._engine = engine or create_engine(database_url, pool_pre_ping=True)
        self._sessions = sessionmaker(bind=self._engine, autoflush=False, autocommit=False)

    def create_schema(self) -> None:
        RagBase.metadata.create_all(self._engine)

    def get_document(self, *, document_id: str) -> DocumentRecord | None:
        with self._sessions() as session:
            row = session.get(RagDocumentRow, document_id)
            return self._to_document(row) if row else None

    def upsert_document(self, document: DocumentRecord) -> bool:
        with self._sessions.begin() as session:
            row = session.get(RagDocumentRow, document.document_id)
            created = row is None
            if row is None:
                row = RagDocumentRow(document_id=document.document_id)
                session.add(row)
            row.tenant_id = document.tenant_id
            row.source_name = document.source_name
            row.source_hash = document.source_hash
            row.raw_uri = document.raw_uri
            row.normalized_uri = document.normalized_uri
            row.parser_name = document.parser_name
            row.parser_version = document.parser_version
            row.embedding_model = document.embedding_model
            row.chunker_version = document.chunker_version
            row.governance_json = json.dumps(asdict(document.governance), default=_json_default, sort_keys=True)
            return created

    def upsert_chunks(self, chunks: list[ChunkRecord]) -> int:
        with self._sessions.begin() as session:
            for chunk in chunks:
                row = session.get(RagChunkRow, chunk.chunk_id)
                if row is None:
                    row = RagChunkRow(chunk_id=chunk.chunk_id)
                    session.add(row)
                row.document_id = chunk.document_id
                row.tenant_id = chunk.tenant_id
                row.text = chunk.text
                row.start_offset = chunk.start_offset
                row.end_offset = chunk.end_offset
                row.metadata_json = json.dumps(chunk.metadata, ensure_ascii=True, sort_keys=True)
        return len(chunks)

    def get_chunks(self, *, chunk_ids: list[str]) -> list[ChunkRecord]:
        if not chunk_ids:
            return []
        with self._sessions() as session:
            rows = {row.chunk_id: row for row in session.query(RagChunkRow).filter(RagChunkRow.chunk_id.in_(chunk_ids))}
        return [self._to_chunk(rows[chunk_id]) for chunk_id in chunk_ids if chunk_id in rows]

    def claim_ingest(self, *, document_id: str, tenant_id: str, source_name: str,
                     source_hash: str, pipeline_version: str, promotion_mode: str = "auto",
                     identity_kind: str = "source", parent_document_id: str | None = None) -> tuple[str, str | None]:
        if promotion_mode not in {"auto", "staged"} or identity_kind not in {"source", "reindex"}:
            raise ValueError("Invalid ingestion mode")
        try:
            with self._sessions.begin() as session:
                session.add(RagSourceRow(tenant_id=tenant_id, source_name=source_name))
                session.flush()
        except IntegrityError:
            pass
        try:
            with self._sessions.begin() as session:
                session.add(RagIngestRow(document_id=document_id, tenant_id=tenant_id,
                                         source_name=source_name, source_hash=source_hash,
                                         pipeline_version=pipeline_version, promotion_mode=promotion_mode,
                                         identity_kind=identity_kind, parent_document_id=parent_document_id))
                session.flush()
        except IntegrityError:
            # Concurrent insertion won the document identity; inspect the committed row.
            pass
        now = _now()
        token = uuid.uuid4().hex
        with self._sessions.begin() as session:
            source = session.get(RagSourceRow, (tenant_id, source_name), with_for_update=True)
            row = session.get(RagIngestRow, document_id, with_for_update=True)
            if row is None or (row.tenant_id, row.source_name, row.source_hash) != (
                tenant_id, source_name, source_hash,
            ):
                return "conflict", None
            if (session.get(RagRetirementRow, document_id) is not None
                    or session.get(RagManagedDeletionRow, document_id) is not None):
                return "retired", None
            if row.pipeline_version != pipeline_version:
                return "version_conflict", None
            if (promotion_mode == "auto" and source.current_document_id
                    and source.current_document_id != document_id
                    and row.status == "pending" and row.attempt_count == 0):
                promotion_mode = "staged"
                parent_document_id = source.current_document_id
                row.promotion_mode = "staged"
                row.parent_document_id = parent_document_id
            if (row.promotion_mode, row.identity_kind, row.parent_document_id) != (
                promotion_mode, identity_kind, parent_document_id,
            ):
                return "mode_conflict", None
            if row.status == "indexed":
                if row.promotion_mode == "staged":
                    return "indexed", None
                return ("indexed" if source.current_document_id == document_id else "superseded"), None
            if row.attempt_count and row.expected_current_id != source.current_document_id:
                return "version_conflict", None
            if row.attempt_count >= MAX_INGEST_ATTEMPTS:
                return "exhausted", None
            if row.status == "processing" and row.lease_expires_at and row.lease_expires_at > now:
                return "busy", None
            row.status = "processing"
            row.expected_current_id = source.current_document_id
            if row.expected_revision is None:
                row.expected_revision = source.revision
            row.attempt_count += 1
            row.run_token = token
            row.lease_expires_at = now + INGEST_LEASE
            row.error_code = None
            row.updated_at = now
        return "claimed", token

    def get_ingest(self, *, document_id: str) -> IngestState | None:
        with self._sessions() as session:
            row = session.get(RagIngestRow, document_id)
            return self._to_ingest(row) if row else None

    def record_ingest_artifacts(self, *, document_id: str, token: str, raw_uri: str | None = None,
                                normalized_uri: str | None = None) -> bool:
        values = {"updated_at": _now()}
        if raw_uri is not None:
            values["raw_uri"] = raw_uri
        if normalized_uri is not None:
            values["normalized_uri"] = normalized_uri
        with self._sessions.begin() as session:
            result = session.execute(update(RagIngestRow).where(
                RagIngestRow.document_id == document_id, RagIngestRow.run_token == token,
                RagIngestRow.status == "processing",
            ).values(**values))
            return result.rowcount == 1

    def complete_ingest(self, *, document: DocumentRecord, chunks: list[ChunkRecord], token: str) -> bool:
        with self._sessions.begin() as session:
            source = session.get(RagSourceRow, (document.tenant_id, document.source_name), with_for_update=True)
            row = session.get(RagIngestRow, document.document_id, with_for_update=True)
            if source is None or row is None or row.run_token != token or row.status != "processing" or row.tenant_id != document.tenant_id:
                return False
            if session.get(RagManagedDeletionRow, document.document_id) is not None:
                return False
            if row.promotion_mode == "auto" and source.current_document_id != row.expected_current_id:
                row.status = "failed"
                row.error_code = "VersionConflict"
                row.run_token = None
                row.lease_expires_at = None
                row.updated_at = _now()
                return False
            self._save_document(session, document)
            self._save_chunks(session, chunks)
            if row.promotion_mode == "auto":
                source.current_document_id = document.document_id
                source.revision += 1
            row.status = "indexed"
            row.run_token = None
            row.lease_expires_at = None
            row.raw_uri = document.raw_uri
            row.normalized_uri = document.normalized_uri
            row.expected_chunks = len(chunks)
            row.updated_at = _now()
        return True

    def fail_ingest(self, *, document_id: str, token: str, error_code: str) -> bool:
        with self._sessions.begin() as session:
            result = session.execute(update(RagIngestRow).where(
                RagIngestRow.document_id == document_id, RagIngestRow.run_token == token,
                RagIngestRow.status == "processing",
            ).values(status="failed", run_token=None, lease_expires_at=None,
                     error_code=error_code[:64], updated_at=_now()))
            return result.rowcount == 1

    def list_ingests(self, *, tenant_id: str, limit: int) -> list[IngestState]:
        with self._sessions() as session:
            rows = session.scalars(select(RagIngestRow).where(RagIngestRow.tenant_id == tenant_id)
                                   .order_by(RagIngestRow.document_id).limit(limit)).all()
            return [self._to_ingest(row) for row in rows]

    def get_ready_chunks(self, *, tenant_id: str, chunk_ids: list[str]) -> list[ChunkRecord]:
        if not chunk_ids:
            return []
        chunk_ids = list(dict.fromkeys(chunk_ids))
        with self._sessions() as session:
            rows = session.execute(select(RagChunkRow, RagDocumentRow, RagIngestRow)
                .join(RagDocumentRow, RagDocumentRow.document_id == RagChunkRow.document_id)
                .join(RagIngestRow, RagIngestRow.document_id == RagChunkRow.document_id)
                .join(RagSourceRow, (RagSourceRow.tenant_id == RagDocumentRow.tenant_id)
                      & (RagSourceRow.source_name == RagDocumentRow.source_name))
                .outerjoin(RagRetirementRow, RagRetirementRow.document_id == RagDocumentRow.document_id)
                .where(RagChunkRow.chunk_id.in_(chunk_ids), RagChunkRow.tenant_id == tenant_id,
                       RagDocumentRow.tenant_id == tenant_id, RagIngestRow.tenant_id == tenant_id,
                       RagIngestRow.status == "indexed",
                       RagRetirementRow.document_id.is_(None),
                       RagSourceRow.current_document_id == RagDocumentRow.document_id)).all()
            ready = {}
            governance_cache: dict[str, bool] = {}
            for chunk, document, ingest in rows:
                value = self._to_chunk(chunk)
                if document.document_id not in governance_cache:
                    governance_cache[document.document_id] = _governance_from_json(document.governance_json).is_retrievable()
                if (ingest.source_name == document.source_name
                        and ingest.source_hash == document.source_hash
                        and value.document_id == document.document_id
                        and value.tenant_id == tenant_id
                        and value.metadata.get("pipeline_version") == ingest.pipeline_version
                        and value.metadata.get("parser_version") == document.parser_version
                        and value.metadata.get("chunker_version") == document.chunker_version
                        and value.metadata.get("embedding_version") == document.embedding_model
                        and governance_cache[document.document_id]):
                    ready[chunk.chunk_id] = value
        return [ready[chunk_id] for chunk_id in chunk_ids if chunk_id in ready]

    def list_chunk_ids(self, *, tenant_id: str, limit: int) -> list[str]:
        with self._sessions() as session:
            return list(session.scalars(select(RagChunkRow.chunk_id).where(RagChunkRow.tenant_id == tenant_id)
                                        .order_by(RagChunkRow.chunk_id).limit(limit)))

    def get_source(self, *, tenant_id: str, source_name: str) -> tuple[str | None, int] | None:
        with self._sessions() as session:
            row = session.get(RagSourceRow, (tenant_id, source_name))
            return (row.current_document_id, row.revision) if row else None

    def is_retired(self, *, tenant_id: str, document_id: str) -> bool:
        with self._sessions() as session:
            row = session.get(RagRetirementRow, document_id)
            return row is not None and row.tenant_id == tenant_id

    def list_document_chunks(self, *, tenant_id: str, document_id: str) -> list[ChunkRecord]:
        with self._sessions() as session:
            rows = session.scalars(select(RagChunkRow).where(
                RagChunkRow.tenant_id == tenant_id, RagChunkRow.document_id == document_id,
            ).order_by(RagChunkRow.chunk_id)).all()
            return [self._to_chunk(row) for row in rows]

    def inspect_chunk_references(self, *, tenant_id: str, chunk_ids: list[str]) -> dict[str, dict]:
        """Return only ownership and lifecycle fields, never patient text."""
        if not chunk_ids:
            return {}
        with self._sessions() as session:
            rows = session.execute(select(RagChunkRow, RagDocumentRow, RagIngestRow)
                .outerjoin(RagDocumentRow, RagDocumentRow.document_id == RagChunkRow.document_id)
                .outerjoin(RagIngestRow, RagIngestRow.document_id == RagChunkRow.document_id)
                .where(RagChunkRow.chunk_id.in_(chunk_ids))).all()
            return {chunk.chunk_id: {
                "chunk_tenant": chunk.tenant_id,
                "document_id": chunk.document_id,
                "document_tenant": document.tenant_id if document else None,
                "ingest_tenant": ingest.tenant_id if ingest else None,
                "ingest_status": ingest.status if ingest else None,
                "pipeline_version": ingest.pipeline_version if ingest else None,
                "chunk_pipeline_version": json.loads(chunk.metadata_json).get("pipeline_version"),
            } for chunk, document, ingest in rows if chunk.tenant_id == tenant_id
                or (document is not None and document.tenant_id == tenant_id)}

    def list_documents_page(self, *, tenant_id: str, after_id: str, high_water: str,
                            limit: int) -> list[DocumentRecord]:
        with self._sessions() as session:
            rows = session.scalars(select(RagDocumentRow).where(
                RagDocumentRow.tenant_id == tenant_id,
                RagDocumentRow.document_id > after_id,
                RagDocumentRow.document_id <= high_water,
            ).order_by(RagDocumentRow.document_id).limit(limit)).all()
            return [self._to_document(row) for row in rows]

    def document_high_water(self, *, tenant_id: str) -> str:
        with self._sessions() as session:
            return session.scalar(select(RagDocumentRow.document_id).where(
                RagDocumentRow.tenant_id == tenant_id,
            ).order_by(RagDocumentRow.document_id.desc()).limit(1)) or ""

    def list_ingest_page(self, *, tenant_id: str, after_id: str, high_water: str, limit: int) -> list[IngestState]:
        with self._sessions() as session:
            rows = session.scalars(select(RagIngestRow).where(
                RagIngestRow.tenant_id == tenant_id,
                RagIngestRow.document_id > after_id,
                RagIngestRow.document_id <= high_water,
            ).order_by(RagIngestRow.document_id).limit(limit)).all()
            return [self._to_ingest(row) for row in rows]

    def ingest_high_water(self, *, tenant_id: str) -> str:
        with self._sessions() as session:
            return session.scalar(select(RagIngestRow.document_id).where(
                RagIngestRow.tenant_id == tenant_id,
            ).order_by(RagIngestRow.document_id.desc()).limit(1)) or ""

    def list_legacy_page(self, *, tenant_id: str, after_id: str, limit: int) -> list[DocumentRecord]:
        with self._sessions() as session:
            rows = session.scalars(select(RagDocumentRow).outerjoin(
                RagIngestRow, RagIngestRow.document_id == RagDocumentRow.document_id,
            ).where(RagDocumentRow.tenant_id == tenant_id,
                    RagDocumentRow.document_id > after_id,
                    RagIngestRow.document_id.is_(None))
                .order_by(RagDocumentRow.document_id).limit(limit)).all()
            return [self._to_document(row) for row in rows]

    def count_source_documents(self, *, tenant_id: str, source_name: str) -> int:
        from sqlalchemy import func

        with self._sessions() as session:
            return int(session.scalar(select(func.count()).select_from(RagDocumentRow).where(
                RagDocumentRow.tenant_id == tenant_id, RagDocumentRow.source_name == source_name,
            )) or 0)

    def backfill_verified(self, *, tenant_id: str, document_id: str,
                          pipeline_version: str, actor_id: str) -> str:
        with self._sessions.begin() as session:
            document = session.get(RagDocumentRow, document_id)
            if document is None or document.tenant_id != tenant_id:
                return "ownership_mismatch"
            source = session.get(RagSourceRow, (tenant_id, document.source_name), with_for_update=True)
            document = session.get(RagDocumentRow, document_id, with_for_update=True)
            if session.get(RagIngestRow, document_id):
                return "already_backfilled"
            chunks = session.scalars(select(RagChunkRow).where(
                RagChunkRow.tenant_id == tenant_id, RagChunkRow.document_id == document_id,
            )).all()
            if not chunks or any(json.loads(chunk.metadata_json).get("pipeline_version") != pipeline_version
                                 for chunk in chunks):
                return "metadata_mismatch"
            if source is not None and source.current_document_id not in (None, document_id):
                return "source_conflict"
            if source is None:
                source = RagSourceRow(tenant_id=tenant_id, source_name=document.source_name,
                                      current_document_id=document_id, revision=1)
                session.add(source)
            elif source.current_document_id is None:
                source.current_document_id = document_id
                source.revision += 1
            session.add(RagIngestRow(document_id=document_id, tenant_id=tenant_id,
                source_name=document.source_name, source_hash=document.source_hash,
                pipeline_version=pipeline_version, status="indexed", attempt_count=0,
                raw_uri=document.raw_uri, normalized_uri=document.normalized_uri,
                expected_chunks=len(chunks), promotion_mode="auto", identity_kind="source",
                expected_revision=source.revision - 1))
            session.add(RagLifecycleAuditRow(audit_id=str(uuid.uuid4()), tenant_id=tenant_id,
                document_id=document_id, action="backfill", actor_id=actor_id,
                occurred_at=_now(), detail_code="verified"))
            return "backfilled"

    def promote(self, *, tenant_id: str, document_id: str, expected_revision: int, actor_id: str) -> bool:
        with self._sessions.begin() as session:
            ingest = session.get(RagIngestRow, document_id)
            if (ingest is None or ingest.tenant_id != tenant_id or ingest.status != "indexed"
                    or ingest.promotion_mode != "staged"):
                return False
            source = session.get(RagSourceRow, (tenant_id, ingest.source_name), with_for_update=True)
            ingest = session.get(RagIngestRow, document_id, with_for_update=True)
            document = session.get(RagDocumentRow, document_id)
            if (source is None or document is None or document.tenant_id != tenant_id
                    or document.source_name != ingest.source_name
                    or document.source_hash != ingest.source_hash
                    or source.revision != expected_revision or ingest.expected_revision != expected_revision
                    or source.current_document_id != ingest.expected_current_id
                    or source.current_document_id != ingest.parent_document_id
                    or session.get(RagRetirementRow, document_id) is not None):
                return False
            source.current_document_id = document_id
            source.revision += 1
            session.add(RagLifecycleAuditRow(audit_id=str(uuid.uuid4()), tenant_id=tenant_id,
                document_id=document_id, action="promote", actor_id=actor_id,
                occurred_at=_now(), detail_code="verified"))
            return True

    def retire(self, *, tenant_id: str, document_id: str, actor_id: str, reason_code: str) -> bool:
        with self._sessions.begin() as session:
            document = session.get(RagDocumentRow, document_id)
            if document is None or document.tenant_id != tenant_id:
                return False
            source = session.get(RagSourceRow, (tenant_id, document.source_name), with_for_update=True)
            if source is None or source.current_document_id == document_id:
                return False
            if session.get(RagRetirementRow, document_id):
                return True
            session.add(RagRetirementRow(document_id=document_id, tenant_id=tenant_id,
                retired_at=_now(), actor_id=actor_id, reason_code=reason_code))
            session.add(RagLifecycleAuditRow(audit_id=str(uuid.uuid4()), tenant_id=tenant_id,
                document_id=document_id, action="retire", actor_id=actor_id,
                occurred_at=_now(), detail_code=reason_code))
            return True

    def reset_for_repair(self, *, document_id: str, tenant_id: str, pipeline_version: str) -> bool:
        with self._sessions.begin() as session:
            row = session.get(RagIngestRow, document_id)
            if row is None or row.tenant_id != tenant_id:
                return False
            source = session.get(RagSourceRow, (tenant_id, row.source_name), with_for_update=True)
            row = session.get(RagIngestRow, document_id, with_for_update=True)
            if (source is None or source.current_document_id != document_id
                    or row.pipeline_version != pipeline_version or row.status != "indexed"
                    or row.attempt_count >= MAX_INGEST_ATTEMPTS):
                return False
            row.expected_current_id = document_id
            row.status = "failed"
            row.error_code = "ReconciliationRepair"
            row.updated_at = _now()
            return True

    def retire_managed(self, *, tenant_id: str, document_id: str, actor_id: str) -> None:
        """Fence retrieval and future ingestion before deleting external artifacts.

        Retain immutable metadata/audit rows as a tombstone. This operation is
        idempotent so a failed vector/object cleanup can safely be retried.
        """
        with self._sessions.begin() as session:
            ingest = session.get(RagIngestRow, document_id)
            if ingest is not None:
                if ingest.tenant_id != tenant_id:
                    raise PermissionError("Document tenant mismatch")
                source = session.get(RagSourceRow, (tenant_id, ingest.source_name), with_for_update=True)
                ingest = session.get(RagIngestRow, document_id, with_for_update=True)
                if ingest.status == "processing" and ingest.lease_expires_at and ingest.lease_expires_at > _now():
                    raise ValueError("Ingestion is still running")
                if ingest.status == "processing":
                    ingest.status = "failed"
                    ingest.run_token = None
                    ingest.lease_expires_at = None
                    ingest.error_code = "ManagedDocumentDeleted"
                    ingest.updated_at = _now()
                if source and source.current_document_id == document_id:
                    source.current_document_id = None
                    source.revision += 1
            existing = session.get(RagManagedDeletionRow, document_id)
            if existing is not None:
                if existing.tenant_id != tenant_id:
                    raise PermissionError("Document tenant mismatch")
                return
            session.add(RagManagedDeletionRow(document_id=document_id, tenant_id=tenant_id,
                deleted_at=_now(), actor_id=actor_id))
            if (session.get(RagDocumentRow, document_id) is not None
                    and session.get(RagRetirementRow, document_id) is None):
                session.add(RagRetirementRow(document_id=document_id, tenant_id=tenant_id,
                    retired_at=_now(), actor_id=actor_id, reason_code="admin_document_delete"))
            session.add(RagLifecycleAuditRow(audit_id=str(uuid.uuid4()), tenant_id=tenant_id,
                document_id=document_id, action="delete_managed", actor_id=actor_id,
                occurred_at=_now(), detail_code="retrieval_fenced"))

    def is_managed_deleted(self, *, tenant_id: str, document_id: str) -> bool:
        with self._sessions() as session:
            row = session.get(RagManagedDeletionRow, document_id)
            return row is not None and row.tenant_id == tenant_id

    def transition_governance(
        self,
        *,
        tenant_id: str,
        document_id: str,
        action: str,
        actor_id: str,
        reason: str,
        expected_revision: int,
        classification: str | None = None,
        effective_from: str | None = None,
        policy_version: str = "clinical-knowledge-v1",
    ) -> DocumentRecord | None:
        transitions = {
            "submit": ({"draft", "rejected"}, "pending_review"),
            "approve": ({"pending_review"}, "approved"),
            "reject": ({"pending_review"}, "rejected"),
            "revoke": ({"approved"}, "revoked"),
        }
        if action not in transitions or not actor_id or not reason:
            return None
        allowed_from, target = transitions[action]
        with self._sessions.begin() as session:
            row = session.get(RagDocumentRow, document_id, with_for_update=True)
            if row is None or row.tenant_id != tenant_id:
                return None
            current = _governance_from_json(row.governance_json)
            if current.approval_revision != expected_revision or current.approval_status not in allowed_from:
                return None
            next_classification = classification or current.classification
            if action == "submit" and next_classification not in {"restricted", "synthetic", "approved"}:
                return None
            if action == "approve" and next_classification not in {"synthetic", "approved"}:
                return None
            effective = current.effective_from
            if effective_from:
                try:
                    effective = datetime.fromisoformat(effective_from)
                except ValueError:
                    return None
            now = datetime.now(UTC)
            updated = replace(
                current,
                classification=next_classification,
                approval_status=target,
                approval_revision=current.approval_revision + 1,
                approval_reason=reason,
                policy_version=policy_version,
                effective_from=effective if action == "approve" else current.effective_from,
                reviewed_at=now if action in {"approve", "reject", "revoke"} else current.reviewed_at,
                reviewed_by=actor_id if action in {"approve", "reject", "revoke"} else current.reviewed_by,
            )
            row.governance_json = json.dumps(asdict(updated), default=_json_default, sort_keys=True)
            chunks = session.scalars(
                select(RagChunkRow).where(
                    RagChunkRow.tenant_id == tenant_id,
                    RagChunkRow.document_id == document_id,
                )
            ).all()
            for chunk in chunks:
                metadata = json.loads(chunk.metadata_json)
                metadata.update(
                    knowledge_classification=updated.classification,
                    approval_status=updated.approval_status,
                    approval_revision=updated.approval_revision,
                )
                chunk.metadata_json = json.dumps(metadata, ensure_ascii=True, sort_keys=True)
            session.add(
                RagGovernanceAuditRow(
                    audit_id=str(uuid.uuid4()),
                    tenant_id=tenant_id,
                    document_id=document_id,
                    document_version=current.version,
                    action=action,
                    actor_id=actor_id,
                    reason_code=reason,
                    policy_version=policy_version,
                    from_status=current.approval_status,
                    to_status=target,
                    revision=updated.approval_revision,
                    occurred_at=_now(),
                )
            )
            session.flush()
            return self._to_document(row)

    def list_governance_audit(self, *, tenant_id: str, document_id: str) -> list[dict[str, object]]:
        with self._sessions() as session:
            rows = session.scalars(
                select(RagGovernanceAuditRow)
                .where(
                    RagGovernanceAuditRow.tenant_id == tenant_id,
                    RagGovernanceAuditRow.document_id == document_id,
                )
                .order_by(RagGovernanceAuditRow.occurred_at, RagGovernanceAuditRow.audit_id)
            ).all()
            return [
                {
                    "audit_id": row.audit_id,
                    "tenant_id": row.tenant_id,
                    "document_id": row.document_id,
                    "document_version": row.document_version,
                    "action": row.action,
                    "actor_id": row.actor_id,
                    "reason_code": row.reason_code,
                    "policy_version": row.policy_version,
                    "from_status": row.from_status,
                    "to_status": row.to_status,
                    "revision": row.revision,
                    "occurred_at": row.occurred_at.isoformat(),
                }
                for row in rows
            ]

    @staticmethod
    def _to_ingest(row: RagIngestRow) -> IngestState:
        return IngestState(document_id=row.document_id, tenant_id=row.tenant_id,
                           source_name=row.source_name, source_hash=row.source_hash,
                           pipeline_version=row.pipeline_version,
                           expected_current_id=row.expected_current_id, status=row.status,
                           attempt_count=row.attempt_count, lease_expires_at=row.lease_expires_at,
                           raw_uri=row.raw_uri,
                           normalized_uri=row.normalized_uri, expected_chunks=row.expected_chunks,
                           error_code=row.error_code, promotion_mode=row.promotion_mode,
                           identity_kind=row.identity_kind, parent_document_id=row.parent_document_id,
                           expected_revision=row.expected_revision)

    @staticmethod
    def _save_document(session, document: DocumentRecord) -> None:
        row = session.get(RagDocumentRow, document.document_id)
        if row is None:
            row = RagDocumentRow(document_id=document.document_id)
            session.add(row)
        row.tenant_id = document.tenant_id
        row.source_name = document.source_name
        row.source_hash = document.source_hash
        row.raw_uri = document.raw_uri
        row.normalized_uri = document.normalized_uri
        row.parser_name = document.parser_name
        row.parser_version = document.parser_version
        row.embedding_model = document.embedding_model
        row.chunker_version = document.chunker_version
        row.governance_json = json.dumps(asdict(document.governance), default=_json_default, sort_keys=True)

    @staticmethod
    def _save_chunks(session, chunks: list[ChunkRecord]) -> None:
        for chunk in chunks:
            row = session.get(RagChunkRow, chunk.chunk_id)
            if row is None:
                row = RagChunkRow(chunk_id=chunk.chunk_id)
                session.add(row)
            row.document_id = chunk.document_id
            row.tenant_id = chunk.tenant_id
            row.text = chunk.text
            row.start_offset = chunk.start_offset
            row.end_offset = chunk.end_offset
            row.metadata_json = json.dumps(chunk.metadata, ensure_ascii=True, sort_keys=True)

    @staticmethod
    def _to_document(row: RagDocumentRow) -> DocumentRecord:
        return DocumentRecord(
            document_id=row.document_id,
            tenant_id=row.tenant_id,
            source_name=row.source_name,
            source_hash=row.source_hash,
            raw_uri=row.raw_uri,
            normalized_uri=row.normalized_uri,
            parser_name=row.parser_name,
            parser_version=row.parser_version,
            embedding_model=row.embedding_model,
            chunker_version=row.chunker_version,
            governance=_governance_from_json(row.governance_json),
        )

    @staticmethod
    def _to_chunk(row: RagChunkRow) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            tenant_id=row.tenant_id,
            text=row.text,
            start_offset=row.start_offset,
            end_offset=row.end_offset,
            metadata=json.loads(row.metadata_json),
        )


def _json_default(value):
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def _governance_from_json(value: str | None) -> ClinicalKnowledgeGovernance:
    raw = json.loads(value or "{}")
    for key in ("published_at", "effective_from", "effective_to", "reviewed_at"):
        if raw.get(key):
            raw[key] = datetime.fromisoformat(raw[key])
    return ClinicalKnowledgeGovernance(**raw)
