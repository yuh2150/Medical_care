"""Ingestion-only canonical RAG deployment. No clinical/model/training routes."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi import APIRouter, FastAPI
from sqlalchemy import text

from medical_ai.api.api.rag import router as rag_router
from medical_ai.api.dependencies.auth import validate_auth_settings
from medical_ai.bootstrap.embeddings import build_embeddings
from medical_ai.core.settings import ApplicationSettings
from medical_ai.platform.observability.config import ObservabilitySettings
from medical_ai.platform.observability.logging_config import setup_logging
from medical_ai.platform.observability.metrics import ObservabilityMetrics
from medical_ai.platform.observability.middleware import RequestContextMiddleware
from medical_ai.platform.observability.rag_ingestion import PrometheusRagIngestionObserver
from medical_ai.platform.observability.tracing import init_tracer, instrument_fastapi_app
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser
from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantVectorIndex
from medical_ai.rag.infrastructure.retrieval.reranker import DeterministicLexicalReranker
from medical_ai.rag.infrastructure.storage.s3_documents import S3RagDocumentStorage


class GenerationDisabled:
    def complete(self, *, prompt: str) -> str:
        raise PermissionError('Generation is disabled in this ingestion-only deployment')


def create_app():
    validate_auth_settings()
    settings = ApplicationSettings.from_env()
    if settings.rag_synthetic_demo_mode or settings.rag_knowledge_classification != 'restricted':
        raise RuntimeError('Ingestion deployment requires restricted, unapproved knowledge')
    if settings.rag_outbound_llm_policy != 'blocked':
        raise RuntimeError('Outbound generation must remain blocked')
    for flag in ('MEDICALCARE_TRAINING_ENABLED', 'CARE_CLINICAL_ENABLED', 'ASSISTANT_CLINICAL_ENABLED',
                 'MODEL_RELEASE_OPERATIONS_ENABLED', 'AI08_SYNTHETIC_DEMO_ENABLED'):
        if os.getenv(flag, 'false').lower() != 'false':
            raise RuntimeError('Training, clinical and model release operations must remain disabled')
    observability = ObservabilitySettings()
    setup_logging(observability)
    tracer = init_tracer(observability)
    metrics = ObservabilityMetrics(namespace=observability.service_name.replace('-', '_'))
    repository = PostgresDocumentRepository(settings.database_url)
    object_store = S3ObjectStore(settings)
    index = QdrantVectorIndex(url=settings.qdrant_url, collection_name=settings.qdrant_collection)
    model_path = settings.rag_embedding_model_path
    if settings.rag_embedding_provider == 'local' and (not model_path or not Path(model_path).is_dir()):
        raise RuntimeError('An existing pinned embedding model directory is required')
    embeddings = build_embeddings(settings)
    service = CanonicalRagService(parser=DoclingDocumentParser(), ocr=PaddleOcrFallback(),
        embeddings=embeddings, index=index, repository=repository,
        storage=S3RagDocumentStorage(object_store), reranker=DeterministicLexicalReranker(),
        llm=GenerationDisabled(), outbound_llm_policy=OutboundLlmPolicy('blocked'),
        knowledge_classification='restricted', synthetic_demo_mode=False)

    @asynccontextmanager
    async def lifespan(_app):
        # Explicit staging initialization happens in the operator setup script, not every API boot.
        with repository._engine.connect() as connection:
            connection.execute(text('SELECT 1'))
        object_store._client.head_bucket(Bucket=settings.s3_bucket)
        index._get_client().get_collections()
        yield
        repository._engine.dispose()
        tracer.force_flush()

    app = FastAPI(title='MedicalCare canonical RAG ingestion', lifespan=lifespan)
    app.state.container = SimpleNamespace(settings=settings, rag_service=service,
        rag_ingestion_observer=PrometheusRagIngestionObserver())
    # Reuse the authenticated canonical endpoints, expose no clinical/review/promotion/chat routes.
    app.include_router(APIRouter(routes=[route for route in rag_router.routes
        if route.path in {'/v1/rag/upload', '/v1/rag/health'}
        or route.path.startswith('/v1/rag/admin/documents/')]))
    app.include_router(metrics.router())
    app.add_middleware(RequestContextMiddleware, metrics=metrics, settings=observability)
    instrument_fastapi_app(app, tracer_provider=tracer, settings=observability)

    @app.get('/health/ready')
    def ready():
        with repository._engine.connect() as connection:
            connection.execute(text('SELECT 1'))
        return {'status': 'ready', 'mode': 'ingestion_only', 'clinical_enabled': False, 'training_enabled': False}

    return app
