from __future__ import annotations

from src.agents.rags.domain.models import DocumentChunk
from src.agents.rags.infrastructure.adapters.qdrant_vector_store_adapter import (
    QdrantVectorStoreAdapter,
)


class VectorStoreService:
    """Application-facing service for vector index operations."""

    def collection_exists(self, persist_directory: str, collection_name: str) -> bool:
        adapter = QdrantVectorStoreAdapter(persist_directory=persist_directory)
        return adapter.collection_exists(collection_name)

    def ensure_collection(self, persist_directory: str, collection_name: str) -> bool:
        adapter = QdrantVectorStoreAdapter(persist_directory=persist_directory)
        existed = adapter.collection_exists(collection_name)
        adapter.ensure_collection(collection_name)
        return not existed

    def upsert(
        self,
        persist_directory: str,
        collection_name: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        adapter = QdrantVectorStoreAdapter(persist_directory=persist_directory)
        adapter.ensure_collection(collection_name)
        return adapter.upsert_chunks(
            collection_name=collection_name,
            chunks=chunks,
            embeddings=embeddings,
        )