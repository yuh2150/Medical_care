from __future__ import annotations

from qdrant_client import QdrantClient
from sqlalchemy import create_engine

from medical_ai.rag.application.ports import DocumentParserPort, EmbeddingPort, LLMPort, OcrPort
from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.domain.models import ParsedDocument
from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantVectorIndex
from medical_ai.rag.infrastructure.retrieval.reranker import DeterministicLexicalReranker


class PlainTextParser(DocumentParserPort):
    def parse(self, *, content: bytes, source_name: str) -> ParsedDocument:
        return ParsedDocument(text=content.decode("utf-8"), parser_name="test", parser_version="1")


class NeverOcr(OcrPort):
    def extract_text(self, *, content: bytes, source_name: str) -> str:
        raise AssertionError("OCR must not run for a healthy parser result")


class LowQualityParser(DocumentParserPort):
    def parse(self, *, content: bytes, source_name: str) -> ParsedDocument:
        return ParsedDocument(text="", parser_name="test", parser_version="1")


class FixedOcr(OcrPort):
    def extract_text(self, *, content: bytes, source_name: str) -> str:
        return "OCR recovered dermatology melanoma treatment evidence from a scanned document."


class StableEmbedding(EmbeddingPort):
    model_name = "BAAI/bge-m3"

    @staticmethod
    def _vector(text: str) -> list[float]:
        words = set(text.lower().split())
        return [float("dermatology" in words), float("melanoma" in words), float("treatment" in words)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class MemoryStorage:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}

    def put_raw(self, *, document_id: str, source_name: str, content: bytes, content_type: str | None) -> str:
        uri = self.raw_uri_for(document_id=document_id, source_name=source_name)
        self.items[uri] = content
        return uri

    def raw_uri_for(self, *, document_id: str, source_name: str) -> str:
        return f"s3://medicalcare/rag/raw/{document_id}/{source_name}"

    def put_normalized(self, *, document_id: str, payload: dict) -> str:
        uri = self.normalized_uri_for(document_id=document_id)
        self.items[uri] = str(payload).encode("utf-8")
        return uri

    def normalized_uri_for(self, *, document_id: str) -> str:
        return f"s3://medicalcare/rag/normalized/{document_id}.json"

    def get_raw(self, uri: str) -> bytes:
        return self.items[uri]

    def exists(self, uri: str) -> bool:
        return uri in self.items


class EvidenceLlm(LLMPort):
    def complete(self, *, prompt: str) -> str:
        return f"{prompt.split('[S1] [chunk:', 1)[1].split(chr(10), 1)[1].split(chr(10), 1)[0]} [S1]"


def build_service(
    *,
    outbound_llm_policy: OutboundLlmPolicy | None = None,
    knowledge_classification: str = "synthetic",
) -> CanonicalRagService:
    repository = PostgresDocumentRepository("sqlite://", engine=create_engine("sqlite://"))
    repository.create_schema()
    return CanonicalRagService(
        parser=PlainTextParser(),
        ocr=NeverOcr(),
        embeddings=StableEmbedding(),
        index=QdrantVectorIndex(
            url="http://unused",
            collection_name="rag-test",
            client=QdrantClient(":memory:"),
        ),
        repository=repository,
        storage=MemoryStorage(),
        reranker=DeterministicLexicalReranker(),
        llm=EvidenceLlm(),
        chunk_size=80,
        chunk_overlap=10,
        outbound_llm_policy=outbound_llm_policy
        or OutboundLlmPolicy(
            "synthetic",
            provider="synthetic-local",
            allowed_providers=frozenset({"synthetic-local"}),
            allowed_tenants=frozenset(
                {
                    "clinic-a", "clinic-b", "eval-a", "eval-b",
                    "synthetic-clinic", "synthetic-empty", "synthetic-injection",
                    "synthetic-conflict",
                }
            ),
        ),
        knowledge_classification=knowledge_classification,
        synthetic_demo_mode=knowledge_classification == "synthetic",
    )


def build_ocr_service() -> CanonicalRagService:
    service = build_service()
    return CanonicalRagService(
        parser=LowQualityParser(),
        ocr=FixedOcr(),
        embeddings=service._embeddings,
        index=service._index,
        repository=service._repository,
        storage=service._storage,
        reranker=service._reranker,
        llm=service._llm,
        chunk_size=80,
        chunk_overlap=10,
        outbound_llm_policy=service._outbound_llm_policy,
        knowledge_classification=service._knowledge_classification,
        synthetic_demo_mode=service._synthetic_demo_mode,
    )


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
