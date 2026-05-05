from __future__ import annotations

from src.agents.rags.application.models import DagParams, IngestionRequest
from src.agents.rags.application.use_cases.ingestion_use_case import RagIngestionUseCase
from src.agents.rags.infrastructure.adapters.chroma_vector_store_adapter import ChromaVectorStoreAdapter
from src.agents.rags.infrastructure.adapters.json_metadata_repository import JsonMetadataRepository
from src.agents.rags.infrastructure.adapters.local_dataset_source_adapter import LocalDatasetSourceAdapter
from src.agents.rags.infrastructure.adapters.qdrant_vector_store_adapter import (
    QdrantVectorStoreAdapter,
)
from src.agents.rags.infrastructure.adapters.sentence_transformer_embedding_adapter import (
    SentenceTransformerEmbeddingAdapter,
)
from src.agents.rags.infrastructure.adapters.simple_document_chunker_adapter import SimpleDocumentChunkerAdapter


def default_request() -> IngestionRequest:
    base = IngestionRequest()
    if base.collection_name == "rag-pipeline-environment-battery":
        safe_dataset = base.dataset_name.replace("_", "-").lower()
        return base.model_copy(update={"collection_name": f"rag-pipeline-{safe_dataset}"})
    return base


def build_request(params: dict | None) -> IngestionRequest:
    defaults = default_request()
    return DagParams.model_validate(params or {}).to_request(defaults)


def build_use_case(request: IngestionRequest) -> RagIngestionUseCase:
    backend = request.vector_backend.strip().lower()
    if backend == "chroma":
        vector_store = ChromaVectorStoreAdapter(persist_directory=request.persist_directory)
    else:
        vector_store = QdrantVectorStoreAdapter(persist_directory=request.persist_directory)

    return RagIngestionUseCase(
        dataset_source=LocalDatasetSourceAdapter(),
        chunker=SimpleDocumentChunkerAdapter(),
        embeddings=SentenceTransformerEmbeddingAdapter(),
        vector_store=vector_store,
        metadata_repository=JsonMetadataRepository(),
    )
