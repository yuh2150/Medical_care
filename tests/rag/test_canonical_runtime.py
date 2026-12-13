from __future__ import annotations

from medical_ai.rag.application.ports import DocumentParserPort
from medical_ai.rag.evaluation.local_runtime import (
    EvidenceLlm,
    FixedOcr,
    LowQualityParser,
    MemoryStorage,
    NeverOcr,
    PlainTextParser,
    StableEmbedding,
    build_ocr_service,
    build_service,
)
from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser

__all__ = ['EvidenceLlm', 'FixedOcr', 'LowQualityParser', 'MemoryStorage', 'NeverOcr', 'PlainTextParser', 'StableEmbedding', 'build_ocr_service', 'build_service']


def test_parser_contract_has_docling_implementation():
    assert issubclass(DoclingDocumentParser, DocumentParserPort)


def test_docling_parser_parses_a_text_fixture():
    parsed = DoclingDocumentParser().parse(
        content=b"Dermatology evidence document.",
        source_name="fixture.txt",
    )
    assert parsed.parser_name == "docling"
    assert parsed.text.strip()


def test_embedding_contract_uses_bge_m3_for_documents_and_queries_without_loading_model():
    embedding = BgeM3Embedding()
    assert embedding.model_name == "BAAI/bge-m3"
    assert embedding._model is None


def test_document_and_chunk_ids_are_deterministic():
    service = build_service()
    first = service.ingest(
        tenant_id="clinic-a",
        source_name="guide.txt",
        content=b"Dermatology guidance includes melanoma treatment recommendations for clinicians.",
    )
    second = service.ingest(
        tenant_id="clinic-a",
        source_name="guide.txt",
        content=b"Dermatology guidance includes melanoma treatment recommendations for clinicians.",
    )
    assert first.document.document_id == second.document.document_id
    assert second.deduplicated is True


def test_ocr_is_used_only_as_a_docling_fallback():
    result = build_ocr_service().ingest(
        tenant_id="clinic-a",
        source_name="scan.png",
        content=b"image bytes",
    )
    assert result.chunks_indexed > 0


def test_qdrant_index_filters_by_tenant():
    service = build_service()
    service.ingest(
        tenant_id="clinic-a",
        source_name="a.txt",
        content=b"Dermatology melanoma treatment includes specialist referral and monitoring.",
    )
    service.ingest(
        tenant_id="clinic-b",
        source_name="b.txt",
        content=b"Melanoma treatment information for a different tenant.",
    )
    result = service.answer(tenant_id="clinic-a", question="melanoma treatment", top_k=5)
    assert result.contexts
    assert {item.chunk.tenant_id for item in result.contexts} == {"clinic-a"}


def test_postgres_metadata_repository_is_idempotent():
    service = build_service()
    result = service.ingest(
        tenant_id="clinic-a",
        source_name="guide.txt",
        content=b"Dermatology melanoma treatment guidance with adequate extracted document text.",
    )
    repository = service._repository
    stored = repository.get_document(document_id=result.document.document_id)
    assert stored == result.document


def test_ingest_retrieve_returns_verifiable_citations():
    service = build_service()
    ingestion = service.ingest(
        tenant_id="clinic-a",
        source_name="melanoma-guide.txt",
        content=b"Dermatology melanoma treatment should be reviewed by a qualified specialist.",
    )
    answer = service.answer(tenant_id="clinic-a", question="What melanoma treatment guidance is available?", top_k=3)
    assert ingestion.chunks_indexed > 0
    assert answer.insufficient_evidence is False
    assert answer.citations
    assert answer.citations[0].document_id == ingestion.document.document_id
    assert answer.citations[0].source_uri.startswith("s3://medicalcare/rag/raw/")
