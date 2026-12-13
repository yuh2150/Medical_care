"""Private, synthetic-only FAQ RAG companion. No clinical, upload, approval or training routes."""
from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from prometheus_client import Counter, make_asgi_app
from pydantic import BaseModel, ConfigDict

from medical_ai.bootstrap.embeddings import build_embeddings
from medical_ai.core.settings import ApplicationSettings
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.infrastructure.llm.openai import OpenAiCompatibleLlm
from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser
from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantVectorIndex
from medical_ai.rag.infrastructure.retrieval.reranker import DeterministicLexicalReranker
from medical_ai.rag.infrastructure.storage.s3_documents import S3RagDocumentStorage

QUESTIONS = ("What time does the fictional demo help desk open?",
             "What time does the fictional demo library close?")
TENANT = "litellm-synthetic-demo"
REQUESTS = Counter("medicalcare_litellm_demo_requests_total", "Synthetic FAQ RAG requests", ["status"])


class DemoQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Literal["What time does the fictional demo help desk open?",
                      "What time does the fictional demo library close?"]


def create_app():
    settings = ApplicationSettings.from_env()
    for flag in ("MEDICALCARE_TRAINING_ENABLED", "CARE_CLINICAL_ENABLED", "ASSISTANT_CLINICAL_ENABLED",
                 "MODEL_RELEASE_OPERATIONS_ENABLED", "AI08_SYNTHETIC_DEMO_ENABLED"):
        if os.getenv(flag, "false").lower() != "false":
            raise RuntimeError("Demo requires clinical/training/release flags disabled")
    if (not settings.database_url.endswith("/rag_litellm_demo")
            or settings.qdrant_collection != "litellm_demo_gateway_v1"
            or settings.s3_bucket != "rag-litellm-demo"
            or settings.rag_embedding_provider != "litellm"
            or settings.rag_knowledge_classification != "synthetic"
            or settings.rag_outbound_llm_policy != "synthetic"
            or not settings.rag_synthetic_demo_mode):
        raise RuntimeError("Demo must use its dedicated synthetic stores and gateway profile")
    key = os.environ["RAG_DEMO_SERVICE_KEY"]
    if len(key) < 32:
        raise RuntimeError("A strong private service key is required")
    repository = PostgresDocumentRepository(settings.database_url)
    store = S3ObjectStore(settings)
    service = CanonicalRagService(
        parser=DoclingDocumentParser(), ocr=PaddleOcrFallback(), embeddings=build_embeddings(settings),
        index=QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection),
        repository=repository, storage=S3RagDocumentStorage(store), reranker=DeterministicLexicalReranker(),
        llm=OpenAiCompatibleLlm(model=settings.rag_llm_model, api_key=settings.rag_llm_api_key or "",
                                base_url=settings.rag_llm_base_url),
        outbound_llm_policy=OutboundLlmPolicy("synthetic", provider="litellm",
            allowed_providers=frozenset({"litellm"}), allowed_tenants=frozenset({TENANT})),
        knowledge_classification="synthetic", synthetic_demo_mode=True,
    )

    @asynccontextmanager
    async def lifespan(_app):
        repository.create_schema()
        if settings.s3_bucket not in [b["Name"] for b in store._client.list_buckets()["Buckets"]]:
            store._client.create_bucket(Bucket=settings.s3_bucket)
        service.ingest(tenant_id=TENANT, source_name="fictional-help-desk.txt",
                       content=b"The fictional MedicalCare demo help desk opens at 09:00 every day.")
        service.ingest(tenant_id=TENANT, source_name="fictional-library.txt",
                       content=b"The fictional MedicalCare demo library closes at 18:00 every day.")
        yield
        repository._engine.dispose()

    app = FastAPI(title="MedicalCare synthetic FAQ RAG staging", lifespan=lifespan)
    app.mount("/metrics", make_asgi_app())

    @app.get("/health/ready")
    def ready():
        return {"mode": "synthetic_only", "clinical_enabled": False, "training_enabled": False,
                "embedding_model": settings.rag_embedding_model, "llm_model": settings.rag_llm_model}

    @app.post("/v1/demo/rag/chat")
    def chat(body: DemoQuestion, authorization: str = Header(default="")):
        if not hmac.compare_digest(authorization, "Bearer " + key):
            raise HTTPException(401, "Private service authentication required")
        try:
            result = service.answer(tenant_id=TENANT, question=body.question, top_k=2)
        except RuntimeError:
            REQUESTS.labels("upstream_error").inc()
            raise HTTPException(503, "Demo inference unavailable") from None
        REQUESTS.labels("refused" if result.insufficient_evidence else "answered").inc()
        return {"answer": result.answer, "citations": [asdict(c) for c in result.citations],
                "insufficient_evidence": result.insufficient_evidence, "mode": "synthetic_only",
                "embedding_model": settings.rag_embedding_model, "llm_model": settings.rag_llm_model}

    return app
