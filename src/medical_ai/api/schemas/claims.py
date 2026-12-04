from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClaimVerifyRequest(BaseModel):
    tenant_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=4000)
    max_claims: int = Field(default=8, ge=1, le=12)
    evidence_limit: int = Field(default=5, ge=1, le=10)


class ClaimDecisionResponse(BaseModel):
    claim_id: str
    verdict: Literal[
        "SUPPORTED", "REFUTED", "CONFLICTING", "INSUFFICIENT_EVIDENCE", "OUT_OF_SCOPE"
    ]
    evidence_ids: list[str]
    explanation: str
    uncertainty: str
    requires_review: bool


class EvidenceReferenceResponse(BaseModel):
    evidence_id: str
    document_id: str
    document_version: str
    chunk_id: str
    span_digest: str
    start_offset: int
    end_offset: int
    governance_revision: int
    source_name: str
    source_uri: str
    annotation_source: str
    annotation_version: str


class ClaimVerifyResponse(BaseModel):
    request_id: str
    status: str
    requires_review: bool
    decisions: list[ClaimDecisionResponse]
    evidence: list[EvidenceReferenceResponse]
    provenance: dict[str, object]
