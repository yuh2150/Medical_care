from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["SUPPORTED", "REFUTED", "CONFLICTING", "INSUFFICIENT_EVIDENCE", "OUT_OF_SCOPE"]


class ClinicalClaim(BaseModel):
    claim_id: str
    normalized_proposition: str = Field(min_length=1, max_length=1000)
    medical_entities: list[str] = Field(default_factory=list, max_length=32)
    qualifiers: list[str] = Field(default_factory=list, max_length=16)
    scope: str
    extraction_status: Literal["EXTRACTED", "REVIEW_REQUIRED", "OUT_OF_SCOPE"]
    source_reference: str | None = None


class EvidenceSpan(BaseModel):
    evidence_id: str
    document_id: str
    document_version: str
    chunk_id: str
    span_text: str = Field(exclude=True, repr=False)
    span_digest: str
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    governance_revision: int = Field(ge=0)
    classification: Literal["synthetic", "approved"]
    approval_status: Literal["approved"]
    source_name: str
    source_uri: str
    annotation_source: Literal["synthetic_benchmark", "clinician_reviewed"]
    annotation_version: str
    annotated_verdict: Literal["SUPPORTED", "REFUTED"]


class SupportDecision(BaseModel):
    claim_id: str
    verdict: Verdict
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str
    uncertainty: Literal["LOW", "MEDIUM", "HIGH", "NOT_ESTIMATED"]
    verification_method: str
    requires_review: bool = False


class VerificationProvenance(BaseModel):
    retrieval_method: str = "canonical_rag_retrieval_v1"
    verification_method: str = "reviewed_annotation_entailment_v1"
    policy_version: str = "claim-verification-v1"
    benchmark_version: str | None = None
    provider_used: bool = False
    clinical_accuracy_claimed: bool = False


class VerificationResult(BaseModel):
    claims: list[ClinicalClaim]
    decisions: list[SupportDecision]
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    status: Literal["COMPLETED", "REVIEW_REQUIRED", "REFUSED", "FAILED"]
    requires_review: bool = False
    request_id: str
    provenance: VerificationProvenance = Field(default_factory=VerificationProvenance)
