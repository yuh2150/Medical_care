from __future__ import annotations

from src.agents.rags.domain.models import DocumentChunk
from src.agents.rags.infrastructure.adapters.sentence_transformer_embedding_adapter import (
    SentenceTransformerEmbeddingAdapter,
)
from src.agents.rags.services.vectorstore_service import VectorStoreService


class DocumentIndexingService:
    """Indexes prepared chunks into the configured vector store."""

    def __init__(self, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._embeddings = SentenceTransformerEmbeddingAdapter(embedding_model_name)
        self._vector_store = VectorStoreService()

    def index_documents(
        self,
        chunks: list[DocumentChunk],
        collection_name: str,
        persist_directory: str,
    ) -> int:
        if not chunks:
            raise ValueError("chunks must not be empty")

        vectors = self._embeddings.embed_texts([chunk.content for chunk in chunks])
        return self._vector_store.upsert(
            persist_directory=persist_directory,
            collection_name=collection_name,
            chunks=chunks,
            embeddings=vectors,
        )