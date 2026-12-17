"""Vendor-neutral query processing, fusion and context construction."""
from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import replace

from medical_ai.rag.application.ports import CandidateRerankerPort, DenseRetrieverPort, SparseRetrieverPort
from medical_ai.rag.domain.models import ProcessedQuery, RetrievalCandidate, RetrievalFilters, RetrievedChunk

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "what", "when", "where", "which", "who", "how", "why", "can", "could", "would",
        "should", "does", "did", "have", "has", "had", "into", "about", "your", "their",
        "của", "cho", "với", "này", "những", "các", "được", "trong", "khi", "nào",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z0-9À-ỹ]{3,}", text.casefold())
        if tok not in _STOPWORDS
    }


class QueryProcessor:
    def __init__(self, *, rewrite_enabled: bool = False, rewriter: Callable[[str], str] | None = None) -> None:
        self._rewrite_enabled = rewrite_enabled
        self._rewriter = rewriter

    def process(self, query: str) -> ProcessedQuery:
        original = query.strip()
        if not original:
            raise ValueError("question must not be blank")
        normalized = re.sub(r"\s+", " ", original)
        dense = normalized
        rewrite_used = False
        if self._rewrite_enabled and self._rewriter:
            rewritten = self._rewriter(normalized).strip()
            if rewritten:
                dense, rewrite_used = rewritten, True
        # Lexical search always receives the original normalized terminology.
        return ProcessedQuery(original=original, normalized=normalized, dense_query=dense, lexical_query=normalized, rewrite_used=rewrite_used)


def reciprocal_rank_fusion(
    dense: list[RetrievalCandidate], bm25: list[RetrievalCandidate], *, k: int = 60,
    dense_weight: float = 1.0, bm25_weight: float = 1.0, limit: int | None = None,
) -> list[RetrievalCandidate]:
    """Deterministic, rank-only fusion. Scores from unlike engines are not mixed."""
    if k < 0:
        raise ValueError("rrf k must be non-negative")
    merged: dict[str, RetrievalCandidate] = {}
    conflicted: set[str] = set()
    for source, candidates, weight in (("dense", dense, dense_weight), ("bm25", bm25, bm25_weight)):
        seen_in_source: set[str] = set()
        for position, item in enumerate(candidates, start=1):
            if item.chunk_id in seen_in_source or item.chunk_id in conflicted:
                continue
            seen_in_source.add(item.chunk_id)
            rank = item.dense_rank if source == "dense" else item.bm25_rank
            rank = rank if isinstance(rank, int) and 0 < rank <= 10000 else position
            existing = merged.get(item.chunk_id)
            if existing is not None and (existing.tenant_id != item.tenant_id
                                         or existing.document_id != item.document_id):
                merged.pop(item.chunk_id, None)
                conflicted.add(item.chunk_id)
                continue
            score = weight / (k + rank)
            if existing is None:
                existing = replace(item, fusion_score=0.0)
            sources = tuple(sorted(set(existing.retrieval_sources) | {source}))
            if source == "dense":
                merged[item.chunk_id] = replace(existing, retrieval_sources=sources, dense_score=item.dense_score,
                                                dense_rank=rank, fusion_score=(existing.fusion_score or 0) + score)
            else:
                merged[item.chunk_id] = replace(existing, retrieval_sources=sources, bm25_score=item.bm25_score,
                                                bm25_rank=rank, fusion_score=(existing.fusion_score or 0) + score)
    ordered = sorted(merged.values(), key=lambda item: (-(item.fusion_score or 0.0), item.chunk_id))
    ranked = [replace(item, final_rank=index) for index, item in enumerate(ordered, start=1)]
    return ranked[:limit] if limit is not None else ranked


class NoopCandidateReranker(CandidateRerankerPort):
    async def rerank(self, *, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        return [replace(item, final_rank=index) for index, item in enumerate(candidates[:limit], start=1)]


class RelevanceGate:
    def __init__(
        self,
        *,
        enabled: bool = True,
        threshold: float | None = None,
        min_candidates: int = 0,
        min_term_overlap: int = 0,
    ) -> None:
        self._enabled, self._threshold, self._min_candidates = enabled, threshold, min_candidates
        self._min_term_overlap = max(0, int(min_term_overlap))

    def apply(self, candidates: list[RetrievalCandidate]) -> list[RetrievalCandidate]:
        if not self._enabled or self._threshold is None:
            return candidates
        accepted = [item for item in candidates if (item.reranker_score if item.reranker_score is not None else float("-inf")) >= self._threshold]
        return accepted if len(accepted) >= self._min_candidates else candidates[: self._min_candidates]

    def apply_retrieved(self, contexts: list[RetrievedChunk], *, query: str) -> list[RetrievedChunk]:
        if not self._enabled:
            return contexts
        query_tokens = _content_tokens(query)
        accepted: list[RetrievedChunk] = []
        for item in contexts:
            if self._threshold is not None and item.score < self._threshold:
                continue
            if self._min_term_overlap > 0 and query_tokens:
                text = item.chunk.text if hasattr(item, "chunk") else str(item)
                chunk_tokens = _content_tokens(text)
                if len(query_tokens.intersection(chunk_tokens)) < self._min_term_overlap:
                    continue
            accepted.append(item)
        return accepted


class ContextBuilder:
    def __init__(self, *, max_chunks: int = 8, token_budget: int = 6000, deduplicate: bool = True,
                 max_chunks_per_document: int | None = None, token_counter=None) -> None:
        if not 1 <= max_chunks <= 50 or not 1 <= token_budget <= 12000:
            raise ValueError("Context bounds are invalid")
        self._max_chunks, self._token_budget, self._deduplicate = max_chunks, token_budget, deduplicate
        if max_chunks_per_document is not None and not 1 <= max_chunks_per_document <= 50:
            raise ValueError("Document context quota invalid")
        self._document_quota, self._token_counter = max_chunks_per_document, token_counter

    def build(self, candidates: list[RetrievalCandidate]) -> list[RetrievalCandidate]:
        selected: list[RetrievalCandidate] = []
        seen: set[str] = set()
        used_tokens = 0
        document_counts = {}
        for candidate in candidates:
            words = candidate.content.lower().split()
            fingerprint = " ".join(words)
            if self._deduplicate and fingerprint in seen:
                continue
            estimated = self._token_counter(candidate.content) if self._token_counter else max(1, len(words))
            if not isinstance(estimated, int) or estimated < 1:
                raise ValueError("Invalid context token count")
            if used_tokens + estimated > self._token_budget:
                continue
            if self._document_quota and document_counts.get(candidate.document_id, 0) >= self._document_quota:
                continue
            selected.append(replace(candidate, final_rank=len(selected) + 1))
            seen.add(fingerprint)
            used_tokens += estimated
            document_counts[candidate.document_id] = document_counts.get(candidate.document_id, 0) + 1
            if len(selected) >= self._max_chunks:
                break
        return selected


class HybridRetriever:
    def __init__(self, *, dense: DenseRetrieverPort, sparse: SparseRetrieverPort | None = None, mode: str = "dense",
                 dense_top_k: int = 50, bm25_top_k: int = 50, fusion_top_k: int = 40, rrf_k: int = 60,
                 dense_weight: float = 1.0, bm25_weight: float = 1.0,
                 search_timeout_seconds: float = 10.0) -> None:
        if mode not in {"dense", "hybrid"}:
            raise ValueError("retrieval mode must be dense or hybrid")
        if mode == "hybrid" and sparse is None:
            raise ValueError("hybrid retrieval requires a sparse retriever")
        if (not 1 <= dense_top_k <= 100 or not 1 <= bm25_top_k <= 100 or not 1 <= fusion_top_k <= 100
                or not 0.1 <= search_timeout_seconds <= 60):
            raise ValueError("Hybrid retrieval bounds are invalid")
        self._dense, self._sparse, self._mode = dense, sparse, mode
        self._dense_top_k, self._bm25_top_k, self._fusion_top_k = dense_top_k, bm25_top_k, fusion_top_k
        self._rrf_k, self._dense_weight, self._bm25_weight = rrf_k, dense_weight, bm25_weight
        self._search_timeout = search_timeout_seconds

    async def search(self, *, query: ProcessedQuery, filters: RetrievalFilters) -> list[RetrievalCandidate]:
        if self._mode == "dense":
            result = await asyncio.wait_for(self._dense.search(query=query.dense_query, filters=filters,
                limit=self._dense_top_k), timeout=self._search_timeout)
            return result[:self._dense_top_k]
        dense, sparse = await asyncio.wait_for(asyncio.gather(
            self._dense.search(query=query.dense_query, filters=filters, limit=self._dense_top_k),
            self._sparse.search(query=query.lexical_query, filters=filters, limit=self._bm25_top_k),  # type: ignore[union-attr]
        ), timeout=self._search_timeout)
        return reciprocal_rank_fusion(dense[:self._dense_top_k], sparse[:self._bm25_top_k], k=self._rrf_k,
                                     dense_weight=self._dense_weight,
                                     bm25_weight=self._bm25_weight, limit=self._fusion_top_k)
