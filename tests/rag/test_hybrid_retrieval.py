from __future__ import annotations

import asyncio

from medical_ai.rag.application.ports import DenseRetrieverPort, SparseRetrieverPort
from medical_ai.rag.application.retrieval import HybridRetriever, QueryProcessor, reciprocal_rank_fusion
from medical_ai.rag.domain.models import RetrievalCandidate, RetrievalFilters


def candidate(chunk_id: str, *, dense: int | None = None, bm25: int | None = None) -> RetrievalCandidate:
    return RetrievalCandidate(chunk_id=chunk_id, document_id="doc", tenant_id="tenant", content=chunk_id,
                              retrieval_sources=(("dense",) if dense else ("bm25",)), dense_score=0.9 if dense else None,
                              dense_rank=dense, bm25_score=2.0 if bm25 else None, bm25_rank=bm25)


def test_rrf_merges_by_chunk_id_and_retains_provenance():
    fused = reciprocal_rank_fusion([candidate("a", dense=1), candidate("shared", dense=2)],
                                   [candidate("shared", bm25=1), candidate("b", bm25=2)], k=60)
    shared = next(item for item in fused if item.chunk_id == "shared")
    assert shared.dense_rank == 2 and shared.bm25_rank == 1
    assert set(shared.retrieval_sources) == {"dense", "bm25"}
    assert fused[0].chunk_id == "shared"


def test_rrf_is_deterministic_for_ties_and_empty_inputs():
    assert [item.chunk_id for item in reciprocal_rank_fusion([candidate("z", dense=1), candidate("a", dense=1)], [], k=0)] == ["a", "z"]
    assert reciprocal_rank_fusion([], []) == []


class Dense(DenseRetrieverPort):
    async def search(self, *, query, filters, limit):
        assert filters.tenant_id == "tenant"
        return [candidate("d", dense=1)]


class Sparse(SparseRetrieverPort):
    async def search(self, *, query, filters, limit):
        assert query == "ICD 10 C43"
        return [candidate("s", bm25=1)]


def test_hybrid_runs_and_preserves_lexical_query():
    retriever = HybridRetriever(dense=Dense(), sparse=Sparse(), mode="hybrid")
    processed = QueryProcessor(rewrite_enabled=True, rewriter=lambda _: "semantic melanoma").process("ICD 10 C43")
    result = asyncio.run(retriever.search(query=processed, filters=RetrievalFilters(tenant_id="tenant")))
    assert {item.chunk_id for item in result} == {"d", "s"}


def test_missing_tenant_fails_closed():
    try:
        RetrievalFilters(tenant_id=" ")
    except ValueError:
        return
    raise AssertionError("missing tenant must fail closed")
