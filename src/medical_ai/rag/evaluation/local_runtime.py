"""Explicit synthetic-only in-memory adapters for offline evaluation. No network or clinical serving."""
from __future__ import annotations

from qdrant_client import QdrantClient
from sqlalchemy import create_engine

from medical_ai.rag.application.ports import DocumentParserPort, EmbeddingPort, LLMPort, OcrPort
from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.domain.models import ParsedDocument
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
