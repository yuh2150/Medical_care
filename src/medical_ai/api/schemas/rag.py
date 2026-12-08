from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class RagChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    document_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)
    languages: list[str] | None = Field(default=None, min_length=1, max_length=20)
    specialties: list[str] | None = Field(default=None, min_length=1, max_length=20)
    publishers: list[str] | None = Field(default=None, min_length=1, max_length=20)


class RagChatResponse(BaseModel):
    answer: str
    contexts: list[dict[str, Any]]
    citations: list[dict[str, Any]] = Field(default_factory=list)
    insufficient_evidence: bool = False


class RagIngestResponse(BaseModel):
    status: str
    docs_path: str
    index_dir: str
    num_files: int
    num_chunks: int
    tenant_id: str | None = None


class RagUploadResponse(BaseModel):
    document_id: str
    status: str
    source_uri: str
    deduplicated: bool


class RagDocumentMutationResponse(BaseModel):
    status: str
    document_id: str
    tenant_id: str
    source_uri: str | None = None
    num_chunks: int | None = None


class RagIngestRequest(BaseModel):
    document_id: str | None = None
    batch_size: int | None = Field(default=None, ge=1, le=1000)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)


class RagReindexTenantRequest(BaseModel):
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    batch_size: int | None = Field(default=None, ge=1, le=1000)


class RagSyncCheckResponse(BaseModel):
    status: str
    tenant_id: str
    collection_name: str
    db_chunk_count: int
    qdrant_point_count: int
    orphan_chunks_count: int
    orphan_vectors_count: int
    orphan_chunks: list[dict[str, str]]
    orphan_vectors: list[dict[str, str]]
    sample_size: int
    limit: int


class GovernanceTransitionRequest(BaseModel):
    tenant_id: str = Field(..., min_length=1, max_length=64)
    expected_revision: int = Field(..., ge=0)
    reason: str = Field(..., min_length=3, max_length=128, pattern=r"^[a-z0-9_.-]+$")
    classification: Literal["restricted", "synthetic", "approved"] | None = None
    effective_from: datetime | None = None


class GovernanceResponse(BaseModel):
    document_id: str
    tenant_id: str
    version: str
    classification: str | None
    approval_status: str
    approval_revision: int
    approval_reason: str | None
    reviewed_by: str | None
    reviewed_at: datetime | None
    effective_from: datetime | None
    policy_version: str
