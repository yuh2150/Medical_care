from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RagChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)


class RagChatResponse(BaseModel):
    answer: str
    contexts: List[Dict[str, Any]]


class RagIngestResponse(BaseModel):
    status: str
    docs_path: str
    index_dir: str
    num_files: int
    num_chunks: int
    tenant_id: Optional[str] = None


class RagUploadResponse(BaseModel):
    document_id: str
    status: str
    source_uri: str
    deduplicated: bool


class RagDocumentMutationResponse(BaseModel):
    status: str
    document_id: str
    tenant_id: str
    source_uri: Optional[str] = None
    num_chunks: Optional[int] = None


class RagIngestRequest(BaseModel):
    document_id: Optional[str] = None
    batch_size: Optional[int] = Field(default=None, ge=1, le=1000)
    tenant_id: str = Field(default="default", min_length=1, max_length=64)


class RagReindexTenantRequest(BaseModel):
    tenant_id: str = Field(default="default", min_length=1, max_length=64)
    batch_size: Optional[int] = Field(default=None, ge=1, le=1000)


class RagSyncCheckResponse(BaseModel):
    status: str
    tenant_id: str
    collection_name: str
    db_chunk_count: int
    qdrant_point_count: int
    orphan_chunks_count: int
    orphan_vectors_count: int
    orphan_chunks: List[Dict[str, str]]
    orphan_vectors: List[Dict[str, str]]
    sample_size: int
    limit: int
