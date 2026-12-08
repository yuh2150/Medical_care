"""OpenSearch BM25 adapter. Imported/wired only for hybrid mode."""
from __future__ import annotations

import asyncio
from typing import Any

import requests

from medical_ai.rag.application.ports import SparseRetrieverPort
from medical_ai.rag.domain.models import RetrievalCandidate, RetrievalFilters


class OpenSearchBm25Retriever(SparseRetrieverPort):
    """Small REST adapter using OpenSearch-compatible public APIs only.

    Requests are injectable so unit tests do not require a running cluster.
    """

    def __init__(self, *, url: str, index_name: str, session: requests.Session | None = None, timeout_seconds: float = 5.0,
                 title_boost: float = 2.0) -> None:
        if not 0.1 <= title_boost <= 10:
            raise ValueError("BM25 title boost out of bounds")
        self.title_boost = title_boost
        self._url, self._index_name = url.rstrip("/"), index_name
        self._session, self._timeout = session or requests.Session(), timeout_seconds
        self._bootstrapped = False

    def bootstrap(self) -> None:
        response = self._session.put(f"{self._url}/{self._index_name}", json={"mappings": {"properties": {
            "chunk_id": {"type": "keyword"}, "document_id": {"type": "keyword"}, "tenant_id": {"type": "keyword"},
            "acl": {"type": "keyword"}, "source_type": {"type": "keyword"}, "source_uri": {"type": "keyword", "index": False},
            "title": {"type": "text"}, "section": {"type": "text"}, "section_path": {"type": "keyword"},
            "content": {"type": "text"}, "created_at": {"type": "date"}, "updated_at": {"type": "date"},
            "parser_version": {"type": "keyword"}, "chunker_version": {"type": "keyword"},
            "embedding_version": {"type": "keyword"}, "index_version": {"type": "keyword"},
            "pipeline_version": {"type": "keyword"}, "review_status": {"type": "keyword"},
            "language": {"type": "keyword"}, "specialty": {"type": "keyword"}, "publisher": {"type": "keyword"},
            "license_id": {"type": "keyword"},
        }}}, timeout=self._timeout)
        if response.status_code not in (200, 201) and not (
            response.status_code == 400
            and response.json().get("error", {}).get("type") == "resource_already_exists_exception"
        ):
            response.raise_for_status()
        self._bootstrapped = True

    def upsert(self, candidate: RetrievalCandidate) -> None:
        if not self._bootstrapped:
            self.bootstrap()
        payload = {"chunk_id": candidate.chunk_id, "document_id": candidate.document_id, "tenant_id": candidate.tenant_id,
                   "content": candidate.content, "title": candidate.title, "section": candidate.section,
                   "source_uri": candidate.source_uri, **candidate.metadata}
        response = self._session.put(f"{self._url}/{self._index_name}/_doc/{candidate.chunk_id}", json=payload, timeout=self._timeout)
        response.raise_for_status()

    def delete_document(self, *, tenant_id: str, document_id: str) -> None:
        response = self._session.post(f"{self._url}/{self._index_name}/_delete_by_query", json={"query": {"bool": {"filter": [
            {"term": {"tenant_id": tenant_id}}, {"term": {"document_id": document_id}}]}}}, timeout=self._timeout)
        response.raise_for_status()

    def list_tenant_chunk_ids(self, *, tenant_id: str, limit: int) -> list[str]:
        if not tenant_id.strip():
            raise ValueError("tenant_id is required for OpenSearch inspection")
        response = self._session.post(f"{self._url}/{self._index_name}/_search", json={
            "size": min(limit, 10000), "_source": ["chunk_id"],
            "query": {"term": {"tenant_id": tenant_id}},
        }, timeout=self._timeout)
        response.raise_for_status()
        return [str(hit.get("_source", {}).get("chunk_id"))
                for hit in response.json().get("hits", {}).get("hits", []) if hit.get("_source", {}).get("chunk_id")]

    def list_document_chunk_ids(self, *, tenant_id: str, document_id: str, limit: int = 10000) -> list[str]:
        response = self._session.post(f"{self._url}/{self._index_name}/_search", json={
            "size": limit, "_source": ["chunk_id"], "track_total_hits": True,
            "query": {"bool": {"filter": [
                {"term": {"tenant_id": tenant_id}}, {"term": {"document_id": document_id}},
            ]}},
        }, timeout=self._timeout)
        response.raise_for_status()
        body = response.json()
        hits = body.get("hits", {})
        total = hits.get("total", {})
        if isinstance(total, dict) and total.get("value", 0) > limit:
            raise RuntimeError("Document index inspection exceeds safe limit")
        return [str(hit.get("_source", {}).get("chunk_id")) for hit in hits.get("hits", [])
                if hit.get("_source", {}).get("chunk_id")]

    def inventory_page(self, *, tenant_id: str, after: list | None, limit: int) -> tuple[list[dict], list | None]:
        if not tenant_id.strip() or not 1 <= limit <= 100:
            raise ValueError("Tenant and bounded page size are required")
        body = {"size": limit + 1, "_source": ["chunk_id", "document_id", "tenant_id", "pipeline_version"],
                "sort": [{"chunk_id": "asc"}],
                "query": {"bool": {"filter": [
                    {"term": {"tenant_id": tenant_id}}, {"exists": {"field": "chunk_id"}},
                ]}}}
        if after is not None:
            body["search_after"] = after
        response = self._session.post(f"{self._url}/{self._index_name}/_search", json=body, timeout=self._timeout)
        response.raise_for_status()
        hits = response.json().get("hits", {}).get("hits", [])
        page = hits[:limit]
        records = [{"record_id": str(hit.get("_id", "")),
                    "chunk_id": hit.get("_source", {}).get("chunk_id"),
                    "document_id": hit.get("_source", {}).get("document_id"),
                    "tenant_id": hit.get("_source", {}).get("tenant_id"),
                    "pipeline_version": hit.get("_source", {}).get("pipeline_version")}
                   for hit in page]
        return records, page[-1].get("sort") if len(hits) > limit else None

    def count_unkeyed_inventory_records(self, *, tenant_id: str) -> int:
        response = self._session.post(f"{self._url}/{self._index_name}/_count", json={
            "query": {"bool": {"filter": [{"term": {"tenant_id": tenant_id}}],
                               "must_not": [{"exists": {"field": "chunk_id"}}]}},
        }, timeout=self._timeout)
        response.raise_for_status()
        return int(response.json()["count"])

    async def search(self, *, query: str, filters: RetrievalFilters, limit: int) -> list[RetrievalCandidate]:
        return await asyncio.to_thread(self._search_sync, query, filters, limit)

    def _search_sync(self, query: str, filters: RetrievalFilters, limit: int) -> list[RetrievalCandidate]:
        clauses: list[dict[str, Any]] = [{"term": {"tenant_id": filters.tenant_id}}, {"term": {"review_status": "PASS"}},
                                          {"bool": {"must_not": [{"exists": {"field": "superseded_by_document_id"}}]}}]
        if filters.document_ids:
            clauses.append({"terms": {"document_id": list(filters.document_ids)}})
        if filters.source_types:
            clauses.append({"terms": {"source_type": list(filters.source_types)}})
        for key, values in (("language", filters.languages), ("specialty", filters.specialties), ("publisher", filters.publishers)):
            if values:
                clauses.append({"terms": {key: list(values)}})
        # Authoritative ACL is checked against PostgreSQL after candidate retrieval.
        if filters.date_from or filters.date_to:
            bounds: dict[str, str] = {}
            if filters.date_from: bounds["gte"] = filters.date_from.isoformat()
            if filters.date_to: bounds["lte"] = filters.date_to.isoformat()
            clauses.append({"range": {"created_at": bounds}})
        body = {"size": limit, "query": {"bool": {"filter": clauses, "must": [{"multi_match": {
            "query": query, "fields": [f"title^{self.title_boost:g}", "section^1.5", "content^1"], "type": "best_fields"}}]}}}
        response = self._session.post(f"{self._url}/{self._index_name}/_search", json=body, timeout=self._timeout)
        response.raise_for_status()
        hits = response.json().get("hits", {}).get("hits", [])
        return [RetrievalCandidate(chunk_id=str(hit["_source"]["chunk_id"]), document_id=str(hit["_source"]["document_id"]),
            tenant_id=str(hit["_source"]["tenant_id"]), content=str(hit["_source"]["content"]), title=hit["_source"].get("title"),
            section=hit["_source"].get("section"), source_uri=hit["_source"].get("source_uri"), metadata=hit["_source"],
            retrieval_sources=("bm25",), bm25_score=float(hit["_score"]), bm25_rank=rank)
            for rank, hit in enumerate(hits, start=1)]
