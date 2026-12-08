from __future__ import annotations

from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from medical_ai.rag.application.ports import DenseRetrieverPort, EmbeddingPort, VectorIndexPort
from medical_ai.rag.domain.models import ChunkRecord, RetrievalCandidate, RetrievalFilters, RetrievedChunk, VectorRecord


class QdrantVectorIndex(VectorIndexPort):
    """Single dense Qdrant index with mandatory tenant payload filtering."""

    def __init__(self, *, url: str, collection_name: str, client: QdrantClient | None = None) -> None:
        self._collection_name = collection_name
        self._url = url
        self._client = client

    def upsert(self, *, records: list[VectorRecord]) -> int:
        if not records:
            return 0
        client = self._get_client()
        self._ensure_collection(client=client, vector_size=len(records[0].vector))
        points = [
            qmodels.PointStruct(
                id=str(UUID(record.chunk.chunk_id)),
                vector=record.vector,
                payload={
                    "chunk_id": record.chunk.chunk_id,
                    "document_id": record.chunk.document_id,
                    "tenant_id": record.chunk.tenant_id,
                    "text": record.chunk.text,
                    "start_offset": record.chunk.start_offset,
                    "end_offset": record.chunk.end_offset,
                    "metadata": record.chunk.metadata,
                    "acl": record.chunk.metadata.get("acl", []),
                    "source_type": record.chunk.metadata.get("source_type"),
                    "index_version": record.chunk.metadata.get("index_version", "v1"),
                    "review_status": record.chunk.metadata.get("review_status", "PASS"),
                },
            )
            for record in records
        ]
        client.upsert(collection_name=self._collection_name, points=points, wait=True)
        return len(points)

    def search(self, *, vector: list[float], tenant_id: str, limit: int) -> list[RetrievedChunk]:
        return self.search_filtered(vector=vector, tenant_id=tenant_id, limit=limit)

    def list_tenant_chunk_ids(self, *, tenant_id: str, limit: int) -> list[str]:
        if not tenant_id.strip():
            raise ValueError("tenant_id is required for Qdrant inspection")
        client = self._get_client()
        if not client.collection_exists(self._collection_name):
            return []
        points, _ = client.scroll(
            collection_name=self._collection_name,
            scroll_filter=qmodels.Filter(must=[qmodels.FieldCondition(
                key="tenant_id", match=qmodels.MatchValue(value=tenant_id),
            )]), limit=limit, with_payload=True, with_vectors=False,
        )
        return [str((point.payload or {}).get("chunk_id")) for point in points if (point.payload or {}).get("chunk_id")]

    def inventory_page(self, *, tenant_id: str, offset: str | None, limit: int) -> tuple[list[dict], str | None]:
        if not tenant_id.strip() or not 1 <= limit <= 100:
            raise ValueError("Tenant and bounded page size are required")
        client = self._get_client()
        if not client.collection_exists(self._collection_name):
            return [], None
        points, next_offset = client.scroll(collection_name=self._collection_name,
            scroll_filter=qmodels.Filter(must=[qmodels.FieldCondition(
                key="tenant_id", match=qmodels.MatchValue(value=tenant_id),
            )]), offset=offset, limit=limit, with_payload=True, with_vectors=False)
        return [{"record_id": str(point.id),
                 "chunk_id": (point.payload or {}).get("chunk_id"),
                 "document_id": (point.payload or {}).get("document_id"),
                 "tenant_id": (point.payload or {}).get("tenant_id"),
                 "pipeline_version": ((point.payload or {}).get("metadata") or {}).get("pipeline_version")}
                for point in points], str(next_offset) if next_offset is not None else None

    def list_document_chunk_ids(self, *, tenant_id: str, document_id: str, limit: int = 10000) -> list[str]:
        client = self._get_client()
        if not client.collection_exists(self._collection_name):
            return []
        points, next_offset = client.scroll(collection_name=self._collection_name,
            scroll_filter=qmodels.Filter(must=[
                qmodels.FieldCondition(key="tenant_id", match=qmodels.MatchValue(value=tenant_id)),
                qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=document_id)),
            ]), limit=limit, with_payload=True, with_vectors=False)
        if next_offset is not None:
            raise RuntimeError("Document index inspection exceeds safe limit")
        return [str((point.payload or {}).get("chunk_id")) for point in points if (point.payload or {}).get("chunk_id")]

    def search_filtered(self, *, vector: list[float], tenant_id: str, limit: int,
                        document_ids: tuple[str, ...] | None = None, source_types: tuple[str, ...] | None = None,
                        acl_identities: tuple[str, ...] = (), languages: tuple[str, ...] | None = None,
                        specialties: tuple[str, ...] | None = None, publishers: tuple[str, ...] | None = None) -> list[RetrievedChunk]:
        if not tenant_id.strip():
            raise ValueError("tenant_id is required for Qdrant retrieval")
        must = [qmodels.FieldCondition(key="tenant_id", match=qmodels.MatchValue(value=tenant_id))]
        must.append(qmodels.FieldCondition(key="review_status", match=qmodels.MatchValue(value="PASS")))
        if document_ids:
            must.append(qmodels.FieldCondition(key="document_id", match=qmodels.MatchAny(any=list(document_ids))))
        if source_types:
            must.append(qmodels.FieldCondition(key="source_type", match=qmodels.MatchAny(any=list(source_types))))
        for key, values in (("language", languages), ("specialty", specialties), ("publisher", publishers)):
            if values:
                must.append(qmodels.FieldCondition(key="metadata." + key, match=qmodels.MatchAny(any=list(values))))
        # ACL is checked against PostgreSQL chunk metadata after candidate retrieval.
        # Canonical ingests have no ACL payload and must remain retrievable within a tenant.
        result = self._get_client().query_points(
            collection_name=self._collection_name,
            query=vector,
            query_filter=qmodels.Filter(must=must),
            limit=limit,
            with_payload=True,
        )
        points = getattr(result, "points", result)
        return [self._to_retrieved(point) for point in points]

    def _ensure_collection(self, *, client: QdrantClient, vector_size: int) -> None:
        if client.collection_exists(self._collection_name):
            return
        client.create_collection(
            collection_name=self._collection_name,
            vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE),
        )
        # Payload indexes make tenant/document/ACL constraints database-side.
        for field, schema in (("tenant_id", qmodels.PayloadSchemaType.KEYWORD), ("document_id", qmodels.PayloadSchemaType.KEYWORD),
                              ("acl", qmodels.PayloadSchemaType.KEYWORD), ("source_type", qmodels.PayloadSchemaType.KEYWORD)):
            client.create_payload_index(collection_name=self._collection_name, field_name=field, field_schema=schema, wait=True)

    def _get_client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(url=self._url, timeout=5, check_compatibility=False)
        return self._client

    def delete_document(self, *, tenant_id: str, document_id: str) -> None:
        """Explicit index cleanup; retain raw source and database audit records."""
        if not tenant_id.strip() or str(UUID(document_id)) != document_id:
            raise ValueError("A tenant and canonical document UUID are required")
        client = self._get_client()
        if not client.collection_exists(self._collection_name):
            return
        client.delete(collection_name=self._collection_name, wait=True,
            points_selector=qmodels.FilterSelector(filter=qmodels.Filter(must=[
                qmodels.FieldCondition(key="tenant_id", match=qmodels.MatchValue(value=tenant_id)),
                qmodels.FieldCondition(key="document_id", match=qmodels.MatchValue(value=document_id)),
            ])))

    @staticmethod
    def _to_retrieved(point) -> RetrievedChunk:
        payload = point.payload or {}
        metadata = dict(payload.get("metadata") or {})
        return RetrievedChunk(
            chunk=ChunkRecord(
                chunk_id=str(payload["chunk_id"]),
                document_id=str(payload["document_id"]),
                tenant_id=str(payload["tenant_id"]),
                text=str(payload["text"]),
                start_offset=int(payload["start_offset"]),
                end_offset=int(payload["end_offset"]),
                metadata=metadata,
            ),
            score=float(point.score),
        )


class QdrantDenseRetriever(DenseRetrieverPort):
    """Async port adapter around the canonical Qdrant index and BGE embeddings."""

    def __init__(self, *, index: QdrantVectorIndex, embeddings: EmbeddingPort) -> None:
        self._index, self._embeddings = index, embeddings

    async def search(self, *, query: str, filters: RetrievalFilters, limit: int) -> list[RetrievalCandidate]:
        # The legacy VectorIndexPort has mandatory server-side tenant filtering;
        # run blocking SDK/model work outside the event loop.
        import asyncio

        def blocking_search():
            return self._index.search_filtered(vector=self._embeddings.embed_query(query), tenant_id=filters.tenant_id, limit=limit,
                document_ids=filters.document_ids, source_types=filters.source_types,
                languages=filters.languages, specialties=filters.specialties, publishers=filters.publishers)
        retrieved = await asyncio.to_thread(blocking_search)
        result: list[RetrievalCandidate] = []
        for rank, item in enumerate(retrieved, start=1):
            metadata = item.chunk.metadata
            result.append(RetrievalCandidate(
                chunk_id=item.chunk.chunk_id, document_id=item.chunk.document_id, tenant_id=item.chunk.tenant_id,
                content=item.chunk.text, title=metadata.get("title") or metadata.get("source_name"),
                section=metadata.get("section"), source_uri=metadata.get("raw_uri"), metadata=metadata,
                retrieval_sources=("dense",), dense_score=item.score, dense_rank=rank,
            ))
        return result
