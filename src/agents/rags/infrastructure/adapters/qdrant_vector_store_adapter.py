from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.agents.rags.domain.exceptions import VectorStoreError
from src.agents.rags.domain.interfaces import VectorStorePort
from src.agents.rags.domain.models import DocumentChunk


class QdrantVectorStoreAdapter(VectorStorePort):
    """Qdrant implementation for vector index port.

    Uses embedded/local Qdrant storage when a filesystem path is provided.
    """

    def __init__(
        self,
        persist_directory: str,
        vector_size: int = 384,
        distance: qmodels.Distance = qmodels.Distance.COSINE,
    ) -> None:
        self._client = QdrantClient(path=persist_directory)
        self._vector_size = vector_size
        self._distance = distance

    def collection_exists(self, collection_name: str) -> bool:
        try:
            return self._client.collection_exists(collection_name=collection_name)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to check collection '{collection_name}' in Qdrant"
            ) from exc

    def ensure_collection(self, collection_name: str) -> None:
        try:
            if self._client.collection_exists(collection_name=collection_name):
                return
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self._vector_size,
                    distance=self._distance,
                ),
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to ensure collection '{collection_name}' in Qdrant"
            ) from exc

    def upsert_chunks(
        self,
        collection_name: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise VectorStoreError("Chunk and embedding lengths do not match")
        if not chunks:
            return 0

        try:
            if not self._client.collection_exists(collection_name=collection_name):
                dynamic_size = len(embeddings[0])
                self._client.create_collection(
                    collection_name=collection_name,
                    vectors_config=qmodels.VectorParams(
                        size=dynamic_size,
                        distance=self._distance,
                    ),
                )

            points: list[qmodels.PointStruct] = []
            for chunk, vector in zip(chunks, embeddings):
                payload = {
                    **(chunk.metadata or {}),
                    "document_id": chunk.document_id,
                    "content": chunk.content,
                }
                points.append(
                    qmodels.PointStruct(
                        id=chunk.chunk_id,
                        vector=vector,
                        payload=payload,
                    )
                )

            self._client.upsert(collection_name=collection_name, points=points, wait=True)
            return len(points)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert chunks into Qdrant collection '{collection_name}'"
            ) from exc
