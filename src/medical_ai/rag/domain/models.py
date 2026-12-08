from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any
from uuid import NAMESPACE_URL, uuid5


def document_id_for(*, tenant_id: str, source_name: str, content: bytes) -> str:
    """Make a source version identity stable across retries and workers."""
    digest = sha256(content).hexdigest()
    return str(uuid5(NAMESPACE_URL, f"medical-ai-rag:{tenant_id}:{source_name}:{digest}"))


def chunk_id_for(*, document_id: str, start_offset: int, end_offset: int, chunker_version: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{document_id}:{chunker_version}:{start_offset}:{end_offset}"))


class IngestConflict(Exception):
    """A document version is already processing or needs explicit review."""


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    text: str
    parser_name: str
    parser_version: str
    used_ocr: bool = False
    pages: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    document_id: str
    tenant_id: str
    source_name: str
    source_hash: str
    raw_uri: str
    normalized_uri: str
    parser_name: str
    parser_version: str
    embedding_model: str
    chunker_version: str
    governance: ClinicalKnowledgeGovernance = field(default_factory=lambda: ClinicalKnowledgeGovernance())


@dataclass(frozen=True, slots=True)
class ClinicalKnowledgeGovernance:
    """Version-scoped quality and human approval metadata."""

    version: str = "1"
    published_at: datetime | None = None
    effective_from: datetime | None = None
    effective_to: datetime | None = None
    review_status: str = "PASS"  # PASS | REVIEW_REQUIRED | REJECTED | RETIRED
    classification: str | None = None  # restricted | synthetic | approved
    approval_status: str = "draft"  # draft | pending_review | approved | rejected | revoked
    approval_revision: int = 0
    approval_reason: str | None = None
    policy_version: str = "clinical-knowledge-v1"
    reviewed_at: datetime | None = None
    reviewed_by: str | None = None
    document_type: str | None = None
    publisher: str | None = None
    jurisdiction: str | None = None
    specialty: str | None = None
    trust_tier: str | None = None
    supersedes_document_id: str | None = None

    def is_retrievable(self, *, at: datetime | None = None) -> bool:
        at = at or datetime.now(UTC)
        if (
            self.review_status != "PASS"
            or self.approval_status != "approved"
            or self.classification not in {"synthetic", "approved"}
            or self.supersedes_document_id
        ):
            return False
        if self.effective_from and self.effective_from > at:
            return False
        return not self.effective_to or self.effective_to >= at


@dataclass(frozen=True, slots=True)
class IngestionQualityResult:
    status: str  # PASS | REVIEW_REQUIRED | REJECTED
    reasons: tuple[str, ...] = ()
    language: str | None = None
    ocr_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    tenant_id: str
    text: str
    start_offset: int
    end_offset: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VectorRecord:
    chunk: ChunkRecord
    vector: list[float]


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: ChunkRecord
    score: float


@dataclass(frozen=True, slots=True)
class VerifiedEvidenceChunk:
    """Repository-validated evidence returned by the canonical RAG boundary."""

    chunk: ChunkRecord
    score: float
    document_version: str
    governance_revision: int
    classification: str
    approval_status: str
    source_name: str
    source_uri: str
    text_digest: str


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Authorization and metadata constraints passed to *every* backend query.

    ``tenant_id`` deliberately has no default: a missing tenant must never turn
    into a global corpus search.
    """

    tenant_id: str
    principal_ids: tuple[str, ...] = ()
    roles: tuple[str, ...] = ()
    document_ids: tuple[str, ...] | None = None
    source_types: tuple[str, ...] | None = None
    languages: tuple[str, ...] | None = None
    specialties: tuple[str, ...] | None = None
    publishers: tuple[str, ...] | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None

    def __post_init__(self) -> None:
        if not self.tenant_id.strip():
            raise ValueError("tenant_id is required for retrieval")
        for values in (self.document_ids, self.source_types, self.languages, self.specialties, self.publishers):
            if values is not None and (not values or len(values) > 20 or any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in values)):
                raise ValueError("Retrieval filter must be nonempty and bounded")


@dataclass(frozen=True, slots=True)
class RetrievalCandidate:
    """Backend-neutral candidate retaining ranking provenance end-to-end."""

    chunk_id: str
    document_id: str
    content: str
    tenant_id: str
    title: str | None = None
    section: str | None = None
    source_uri: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    retrieval_sources: tuple[str, ...] = ()
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None
    fusion_score: float | None = None
    reranker_score: float | None = None
    final_rank: int | None = None


@dataclass(frozen=True, slots=True)
class ProcessedQuery:
    original: str
    normalized: str
    dense_query: str
    lexical_query: str
    rewrite_used: bool = False


@dataclass(frozen=True, slots=True)
class Citation:
    document_id: str
    chunk_id: str
    source_uri: str
    source_name: str
    start_offset: int
    end_offset: int
    score: float


@dataclass(frozen=True, slots=True)
class IngestionResult:
    document: DocumentRecord
    chunks_indexed: int
    deduplicated: bool
    prepared: bool = False


@dataclass(frozen=True, slots=True)
class IngestState:
    document_id: str
    tenant_id: str
    source_name: str
    source_hash: str
    pipeline_version: str
    expected_current_id: str | None
    status: str
    attempt_count: int
    lease_expires_at: datetime | None = None
    raw_uri: str | None = None
    normalized_uri: str | None = None
    expected_chunks: int | None = None
    error_code: str | None = None
    promotion_mode: str = "auto"
    identity_kind: str = "source"
    parent_document_id: str | None = None
    expected_revision: int | None = None


def reindex_document_id_for(*, parent_document_id: str, pipeline_version: str, revision: int) -> str:
    return str(uuid5(NAMESPACE_URL, f"rag-reindex:{parent_document_id}:{pipeline_version}:{revision}"))


@dataclass(frozen=True, slots=True)
class AnswerResult:
    answer: str
    citations: list[Citation]
    contexts: list[RetrievedChunk]
    insufficient_evidence: bool = False
    provenance: dict[str, Any] = field(default_factory=dict)
