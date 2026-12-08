"""Attach research runners to the exact isolated canonical corpus checkpoint."""

from __future__ import annotations

import json
import os
from pathlib import Path

from medical_ai.core.settings import ApplicationSettings
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.application.medical_query import MedicalQueryProcessor
from medical_ai.rag.application.semantic_chunking import SemanticChunker
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser
from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from medical_ai.rag.infrastructure.retrieval.cross_encoder import SentenceTransformersCrossEncoder
from medical_ai.rag.infrastructure.retrieval.opensearch_index import OpenSearchBm25Retriever
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantDenseRetriever, QdrantVectorIndex
from medical_ai.rag.infrastructure.retrieval.reranker import DeterministicLexicalReranker
from medical_ai.rag.infrastructure.storage.s3_documents import S3RagDocumentStorage
from scripts.verify_live_rag import GenerationHold


def attach_runtime(checkpoint_path=None):
    status = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    checkpoint_path = Path(checkpoint_path or status["tasks"]["kb_semantic_ingestion"]["evidence"][0])
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    run_id = checkpoint["run_id"]
    os.environ.update(
        S3_ENDPOINT_URL="http://127.0.0.1:58000",
        S3_ACCESS_KEY="isolated-test",
        S3_SECRET_KEY="isolated-test-only-password",
        S3_BUCKET="knowledge-" + run_id,
        OTEL_TRACING_ENABLED="false",
        HF_HUB_OFFLINE="1",
    )
    index = QdrantVectorIndex(url="http://127.0.0.1:56333", collection_name="knowledge_" + run_id)
    embeddings = BgeM3Embedding(model_name="artifacts/models/bge-m3")
    embeddings._load_model().max_seq_length = 512
    dense = QdrantDenseRetriever(index=index, embeddings=embeddings)
    sparse = OpenSearchBm25Retriever(url="http://127.0.0.1:58001", index_name="knowledge-" + run_id)
    repository = PostgresDocumentRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    llm = GenerationHold()
    service = CanonicalRagService(
        parser=DoclingDocumentParser(),
        ocr=PaddleOcrFallback(),
        embeddings=embeddings,
        index=index,
        repository=repository,
        storage=S3RagDocumentStorage(S3ObjectStore(ApplicationSettings.from_env())),
        reranker=DeterministicLexicalReranker(),
        llm=llm,
        sparse_index=sparse,
        semantic_chunker=SemanticChunker(embeddings),
        query_processor=MedicalQueryProcessor(),
    )
    if checkpoint["chunker_version"] != service._chunker_version:
        raise ValueError("Research runtime chunker differs from indexed checkpoint")
    reranker = SentenceTransformersCrossEncoder(model_name="artifacts/models/bge-reranker-v2-m3")
    return {
        "checkpoint": checkpoint,
        "checkpoint_path": checkpoint_path,
        "embeddings": embeddings,
        "dense": dense,
        "sparse": sparse,
        "reranker": reranker,
        "repository": repository,
        "service": service,
        "llm": llm,
    }
