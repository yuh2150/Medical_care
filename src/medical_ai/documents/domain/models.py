from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from medical_ai.claims.domain.models import ClinicalClaim, SupportDecision


class DocumentSourceReference(BaseModel):
    page: int = Field(ge=1)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    span_digest: str
    section_id: str | None = None


class DocumentSection(BaseModel):
    section_id: str
    heading: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    text: str = Field(repr=False)
    text_digest: str
    source: DocumentSourceReference


class DocumentTable(BaseModel):
    table_id: str
    headers: list[str]
    rows: list[list[str]]
    source: DocumentSourceReference
    extraction_method: str = "markdown_table_v1"
    validation_status: Literal["VALID", "REVIEW_REQUIRED"]


class ExtractedMedicalField(BaseModel):
    field_name: str
    extracted_value: str
    unit: str | None = None
    source: DocumentSourceReference
    extraction_method: str
    validation_status: Literal["UNVERIFIED", "REVIEW_REQUIRED"] = "UNVERIFIED"
    uncertainty: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    missing_reason: str | None = None


class DocumentSummary(BaseModel):
    bullets: list[str] = Field(default_factory=list, max_length=8)
    source_references: list[DocumentSourceReference] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    uncertainty: Literal["LOW", "MEDIUM", "HIGH"]
    safety_flags: list[str] = Field(default_factory=list)
    verification_status: Literal["EXTRACTIVE_UNVERIFIED", "UNAVAILABLE"]
    method: str = "extractive_sentence_v1"


class DocumentClaimCandidate(BaseModel):
    claim: ClinicalClaim
    source: DocumentSourceReference
    verification: SupportDecision | None = None
    annotation_status: Literal["CANDIDATE", "REVIEW_REQUIRED"] = "CANDIDATE"


class DocumentAnalysis(BaseModel):
    document_id: str
    tenant_id: str
    content_hash: str
    source_name: str
    content_type: str
    document_class: Literal["synthetic_knowledge"]
    document_type: Literal[
        "medical_report", "laboratory_report", "clinical_note",
        "prescription", "medical_guideline", "unknown",
    ]
    parser_name: str
    parser_version: str
    processing_status: Literal["COMPLETED", "REVIEW_REQUIRED", "FAILED"]
    page_count: int = Field(ge=1, le=100)
    sections: list[DocumentSection]
    tables: list[DocumentTable]
    fields: list[ExtractedMedicalField]
    summary: DocumentSummary
    claim_candidates: list[DocumentClaimCandidate]
    warnings: list[str] = Field(default_factory=list)
    requires_review: bool = False
    artifact_revision: int = 1
    provider_used: bool = False
    source_artifact_uri: str = Field(repr=False)
    analysis_artifact_uri: str | None = Field(default=None, exclude=True, repr=False)


class DocumentQuestionResult(BaseModel):
    document_id: str
    answer: str
    citations: list[DocumentSourceReference]
    status: Literal["ANSWERED", "INSUFFICIENT_EVIDENCE", "REFUSED"]
    request_id: str
