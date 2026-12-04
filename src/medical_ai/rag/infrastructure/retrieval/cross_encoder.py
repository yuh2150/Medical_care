from __future__ import annotations

import asyncio
from dataclasses import replace

from medical_ai.rag.application.ports import CandidateRerankerPort
from medical_ai.rag.domain.models import RetrievalCandidate


class SentenceTransformersCrossEncoder(CandidateRerankerPort):
    """Lazy CPU-compatible cross encoder; the model is never loaded at boot."""

    def __init__(self, *, model_name: str) -> None:
        self._model_name, self._model = model_name, None

    async def rerank(self, *, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        return await asyncio.to_thread(self._rerank_sync, query, candidates, limit)

    def _rerank_sync(self, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        if not candidates:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._model_name)
        scores = self._model.predict([(query, item.content) for item in candidates])
        ranked = sorted((replace(item, reranker_score=float(score)) for item, score in zip(candidates, scores)),
                        key=lambda item: (-(item.reranker_score or 0.0), item.chunk_id))[:limit]
        return [replace(item, final_rank=rank) for rank, item in enumerate(ranked, start=1)]
