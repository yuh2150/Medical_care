from __future__ import annotations

import chromadb

from src.agents.rags.domain.exceptions import VectorStoreError
from src.agents.rags.domain.interfaces import VectorStorePort
from src.agents.rags.domain.models import DocumentChunk


class ChromaVectorStoreAdapter(VectorStorePort):
    def __init__(self, persist_directory: str) -> None:
        self._client = chromadb.PersistentClient(path=persist_directory)

    def collection_exists(self, collection_name: str) -> bool:
        try:
            self._client.get_collection(name=collection_name)
            return True
        except chromadb.errors.NotFoundError:
            return False

    def ensure_collection(self, collection_name: str) -> None:
        try:
            self._client.get_collection(name=collection_name)
        except chromadb.errors.NotFoundError:
            self._client.create_collection(name=collection_name)
        except Exception as exc:
            raise VectorStoreError(f"Failed to ensure collection '{collection_name}'") from exc

    def upsert_chunks(self, collection_name: str, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk and embedding lengths do not match")

        try:
            collection = self._client.get_collection(name=collection_name)
            collection.upsert(
                ids=[chunk.chunk_id for chunk in chunks],
                documents=[chunk.content for chunk in chunks],
                metadatas=[chunk.metadata for chunk in chunks],
                embeddings=embeddings,
            )
            return len(chunks)
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks into collection '{collection_name}'") from exc
