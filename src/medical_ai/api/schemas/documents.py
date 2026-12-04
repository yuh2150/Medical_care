from __future__ import annotations

from pydantic import BaseModel, Field


class SourceReferenceResponse(BaseModel):
    page: int
    start_offset: int
    end_offset: int
    span_digest: str
    section_id: str | None = None


class SectionResponse(BaseModel):
    section_id: str
    heading: str
    page_start: int
    page_end: int
    text_digest: str
    excerpt: str
    source: SourceReferenceResponse


class DocumentAnalysisResponse(BaseModel):
    document_id: str
    document_version: int
    content_hash: str
    document_type: str
    processing_status: str
    page_count: int
    structured_sections: list[SectionResponse]
    extracted_fields: list[dict]
    tables: list[dict]
    summary: dict
    claim_candidates: list[dict]
    requires_review: bool
    warnings: list[str]
    provider_used: bool


class DocumentQuestionRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=2000)


class DocumentQuestionResponse(BaseModel):
    document_id: str
    answer: str
    citations: list[SourceReferenceResponse]
    status: str
    request_id: str


class DocumentClaimsRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=64)


class DocumentClaimsResponse(BaseModel):
    document_id: str
    claims: list[dict]
    requires_review: bool
