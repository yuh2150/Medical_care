from __future__ import annotations

from datetime import UTC, datetime, timedelta

from medical_ai.rag.application.clinical_safety import CitationEvidenceValidator, IngestionQualityGate
from medical_ai.rag.domain.models import ChunkRecord, ClinicalKnowledgeGovernance, RetrievedChunk


def test_governance_rejects_retired_and_expired_documents():
    now = datetime.now(UTC)
    assert not ClinicalKnowledgeGovernance(review_status="RETIRED").is_retrievable(at=now)
    assert not ClinicalKnowledgeGovernance(effective_to=now - timedelta(days=1)).is_retrievable(at=now)
    assert not ClinicalKnowledgeGovernance(supersedes_document_id="newer").is_retrievable(at=now)
    assert not ClinicalKnowledgeGovernance().is_retrievable(at=now)
    assert ClinicalKnowledgeGovernance(
        classification="approved", approval_status="approved"
    ).is_retrievable(at=now)


def test_quality_gate_requires_review_for_suspicious_dosage():
    result = IngestionQualityGate().evaluate(text="Dose [ 5 mg once daily. " * 4, used_ocr=False)
    assert result.status == "REVIEW_REQUIRED"


def test_citation_validation_is_tenant_bound_and_rejects_fabricated_ids():
    context = RetrievedChunk(ChunkRecord("chunk", "doc", "tenant-a",
                                          "Synthetic evidence supports specialist review.", 0, 46), 1.0)
    validator = CitationEvidenceValidator()
    assert validator.validate(answer="Synthetic evidence supports specialist review. [S1]",
                              contexts=[context], tenant_id="tenant-a")[0]
    assert not validator.validate(answer="Unsupported claim [S1]", contexts=[context], tenant_id="tenant-a")[0]
    assert not validator.validate(answer="Fabricated [S2]", contexts=[context], tenant_id="tenant-a")[0]
    assert not validator.validate(answer="Wrong tenant [S1]", contexts=[context], tenant_id="tenant-b")[0]
