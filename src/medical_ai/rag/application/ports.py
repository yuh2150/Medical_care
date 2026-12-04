from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from medical_ai.rag.domain.models import (
    ChunkRecord,
    DocumentRecord,
    IngestState,
    ParsedDocument,
    RetrievalCandidate,
    RetrievalFilters,
    RetrievedChunk,
    VectorRecord,
)


class DocumentParserPort(ABC):
    """Consumed by ingestion; Docling is the production implementation."""

    @abstractmethod
    def parse(self, *, content: bytes, source_name: str) -> ParsedDocument: ...


class OcrPort(ABC):
    """Consumed only when parser extraction quality is below policy."""

    @abstractmethod
    def extract_text(self, *, content: bytes, source_name: str) -> str: ...


class EmbeddingPort(ABC):
    """Consumed by both ingestion and query use cases."""

    model_name: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...


class VectorIndexPort(ABC):
    """Consumed by ingestion and retrieval; Qdrant is the sole implementation."""

    @abstractmethod
    def upsert(self, *, records: list[VectorRecord]) -> int: ...

    @abstractmethod
    def search(self, *, vector: list[float], tenant_id: str, limit: int) -> list[RetrievedChunk]: ...


class RerankerPort(ABC):
    """Consumed by retrieval after vector candidates have been collected."""

    @abstractmethod
    def rerank(self, *, query: str, candidates: list[RetrievedChunk], limit: int) -> list[RetrievedChunk]: ...


class DenseRetrieverPort(ABC):
    """Application-facing dense retrieval contract; no Qdrant types leak here."""

    @abstractmethod
    async def search(self, *, query: str, filters: RetrievalFilters, limit: int) -> list[RetrievalCandidate]: ...


class SparseRetrieverPort(ABC):
    """Application-facing lexical retrieval contract."""

    @abstractmethod
    async def search(self, *, query: str, filters: RetrievalFilters, limit: int) -> list[RetrievalCandidate]: ...


class CandidateRerankerPort(ABC):
    @abstractmethod
    async def rerank(
        self, *, query: str, candidates: list[RetrievalCandidate], limit: int
    ) -> list[RetrievalCandidate]: ...


class DocumentRepositoryPort(ABC):
    """PostgreSQL is the source of truth for document and chunk metadata."""

    @abstractmethod
    def get_document(self, *, document_id: str) -> DocumentRecord | None: ...

    @abstractmethod
    def upsert_document(self, document: DocumentRecord) -> bool: ...

    @abstractmethod
    def upsert_chunks(self, chunks: list[ChunkRecord]) -> int: ...

    @abstractmethod
    def get_chunks(self, *, chunk_ids: list[str]) -> list[ChunkRecord]: ...

    @abstractmethod
    def claim_ingest(self, *, document_id: str, tenant_id: str, source_name: str,
                     source_hash: str, pipeline_version: str, promotion_mode: str = "auto",
                     identity_kind: str = "source", parent_document_id: str | None = None) -> tuple[str, str | None]: ...

    @abstractmethod
    def get_ingest(self, *, document_id: str) -> IngestState | None: ...

    @abstractmethod
    def record_ingest_artifacts(self, *, document_id: str, token: str, raw_uri: str | None = None,
                                normalized_uri: str | None = None) -> bool: ...

    @abstractmethod
    def complete_ingest(self, *, document: DocumentRecord, chunks: list[ChunkRecord], token: str) -> bool: ...

    @abstractmethod
    def fail_ingest(self, *, document_id: str, token: str, error_code: str) -> bool: ...

    @abstractmethod
    def list_ingests(self, *, tenant_id: str, limit: int) -> list[IngestState]: ...

    @abstractmethod
    def get_ready_chunks(self, *, tenant_id: str, chunk_ids: list[str]) -> list[ChunkRecord]: ...

    @abstractmethod
    def list_chunk_ids(self, *, tenant_id: str, limit: int) -> list[str]: ...

    @abstractmethod
    def get_source(self, *, tenant_id: str, source_name: str) -> tuple[str | None, int] | None: ...

    @abstractmethod
    def list_document_chunks(self, *, tenant_id: str, document_id: str) -> list[ChunkRecord]: ...

    @abstractmethod
    def promote(self, *, tenant_id: str, document_id: str, expected_revision: int, actor_id: str) -> bool: ...

    @abstractmethod
    def retire(self, *, tenant_id: str, document_id: str, actor_id: str, reason_code: str) -> bool: ...

    @abstractmethod
    def reset_for_repair(self, *, document_id: str, tenant_id: str, pipeline_version: str) -> bool: ...

    @abstractmethod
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
    ) -> DocumentRecord | None: ...

    @abstractmethod
    def list_governance_audit(self, *, tenant_id: str, document_id: str) -> list[dict[str, Any]]: ...


class LLMPort(ABC):
    """Consumed by query use case after context has been bounded and cited."""

    @abstractmethod
    def complete(self, *, prompt: str) -> str: ...


class DocumentStoragePort(ABC):
    """Internal storage contract for immutable raw and normalized artifacts."""

    @abstractmethod
    def put_raw(self, *, document_id: str, source_name: str, content: bytes, content_type: str | None) -> str: ...

    @abstractmethod
    def raw_uri_for(self, *, document_id: str, source_name: str) -> str: ...

    @abstractmethod
    def put_normalized(self, *, document_id: str, payload: dict[str, Any]) -> str: ...

    @abstractmethod
    def normalized_uri_for(self, *, document_id: str) -> str: ...

    @abstractmethod
    def get_raw(self, uri: str) -> bytes: ...

    @abstractmethod
    def exists(self, uri: str) -> bool: ...
