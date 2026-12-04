from __future__ import annotations

from collections import Counter

from medical_ai.rag.application.ports import RerankerPort
from medical_ai.rag.domain.models import RetrievedChunk


class DeterministicLexicalReranker(RerankerPort):
    """Stable, dependency-free reranker until a trained reranker is configured.

    It remains inside the canonical retrieval path, avoiding a second retrieval
    runtime while preserving repeatable test and fallback behavior.
    """

    def rerank(self, *, query: str, candidates: list[RetrievedChunk], limit: int) -> list[RetrievedChunk]:
        terms = Counter(query.lower().split())
        ranked = sorted(
            candidates,
            key=lambda item: (sum(terms[word] for word in item.chunk.text.lower().split()), item.score, item.chunk.chunk_id),
            reverse=True,
        )
        return ranked[:limit]
