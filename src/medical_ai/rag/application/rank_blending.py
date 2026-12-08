"""Rank-only regularization of cross-encoder ranking; never mixes unlike score scales."""

from dataclasses import replace

from medical_ai.rag.domain.models import RetrievalCandidate


def blend_reranking(
    original: list[RetrievalCandidate],
    reranked: list[RetrievalCandidate],
    *,
    weight: float = 1.0,
    k: int = 20,
    limit: int = 40,
) -> list[RetrievalCandidate]:
    if not 0 <= weight <= 1 or not 0 <= k <= 1000 or not 1 <= limit <= 100:
        raise ValueError("Invalid reranking blend bounds")
    prior = {item.chunk_id: (i, item) for i, item in enumerate(original, 1)}
    if len(prior) != len(original) or len({item.chunk_id for item in reranked}) != len(reranked):
        raise ValueError("Duplicate ranking identities")
    scores, ranked = {}, []
    for rank, item in enumerate(reranked, 1):
        if item.chunk_id not in prior:
            raise ValueError("Reranker introduced an untrusted candidate")
        position, authoritative = prior[item.chunk_id]
        if (item.document_id, item.tenant_id, item.content) != (
            authoritative.document_id,
            authoritative.tenant_id,
            authoritative.content,
        ):
            raise ValueError("Reranker changed candidate identity or content")
        scores[item.chunk_id] = (1 - weight) / (k + position) + weight / (k + rank)
        ranked.append(replace(authoritative, reranker_score=item.reranker_score))
    # A reranker must score every candidate, rather than silently dropping tails.
    if set(scores) != set(prior):
        raise ValueError("Reranker candidate coverage changed")
    ranked.sort(key=lambda item: (-scores[item.chunk_id], prior[item.chunk_id][0], item.chunk_id))
    return [replace(item, final_rank=i) for i, item in enumerate(ranked[:limit], 1)]


class BlendedCandidateReranker:
    def __init__(self, reranker, *, weight: float = 1.0, k: int = 20, candidate_limit: int = 40):
        if not 1 <= candidate_limit <= 100 or not 0 <= weight <= 1 or not 0 <= k <= 1000:
            raise ValueError("Invalid reranking configuration")
        self.reranker, self.weight, self.k, self.candidate_limit = reranker, weight, k, candidate_limit

    async def rerank(self, *, query, candidates, limit):
        selected = candidates[: self.candidate_limit]
        if not selected:
            return []
        if self.weight == 0:
            return [replace(item, final_rank=i) for i, item in enumerate(selected[:limit], 1)]
        scored = await self.reranker.rerank(query=query, candidates=selected, limit=len(selected))
        return blend_reranking(selected, scored, weight=self.weight, k=self.k, limit=limit)
