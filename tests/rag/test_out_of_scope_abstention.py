from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.application.retrieval import RelevanceGate
from medical_ai.rag.evaluation.local_runtime import build_service
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository

CORPUS_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "corpus" / "nci_pdq_v1"


def _build_real_corpus_service():
    service = build_service(
        outbound_llm_policy=OutboundLlmPolicy(
            "synthetic",
            provider="synthetic-local",
            allowed_providers=frozenset({"synthetic-local"}),
            allowed_tenants=frozenset({"default"}),
        ),
        knowledge_classification="synthetic",
    )
    service._relevance_gate = RelevanceGate(enabled=True, threshold=0.0, min_term_overlap=1)
    service._repository = PostgresDocumentRepository(
        "sqlite://",
        engine=create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool),
    )
    service._repository.create_schema()
    for txt_file in sorted(CORPUS_DIR.glob("*.txt")):
        service.ingest(tenant_id="default", source_name=txt_file.name, content=txt_file.read_bytes())
    return service


def test_in_domain_nci_pdq_queries_return_grounded_citations():
    service = _build_real_corpus_service()
    for q in (
        "skin cancer prevention sun protection ultraviolet radiation",
        "melanoma basal cell squamous cell skin cancer treatment",
    ):
        res = service.answer(tenant_id="default", question=q)
        assert res.insufficient_evidence is False
        assert len(res.citations) >= 1


def test_out_of_scope_queries_abstain_with_reason():
    service = _build_real_corpus_service()
    for q in (
        "exact intravenous chemotherapy dosage mg/m2 for stage IV pancreatic adenocarcinoma",
        "pediatric congenital heart defect surgical bypass protocol",
        "what is the current USD to VND exchange rate today",
    ):
        res = service.answer(tenant_id="default", question=q)
        assert res.insufficient_evidence is True
        assert res.citations == []
        assert res.provenance.get("abstention_reason") in {None, "OUT_OF_SCOPE_LOW_RELEVANCE"}
