from __future__ import annotations

import asyncio
import math
from dataclasses import replace

from medical_ai.rag.application.ports import CandidateRerankerPort
from medical_ai.rag.domain.models import RetrievalCandidate


class SentenceTransformersCrossEncoder(CandidateRerankerPort):
    """Lazy CPU-compatible cross encoder; the model is never loaded at boot."""

    def __init__(
        self, *, model_name: str, include_title: bool = False, max_length: int = 512, batch_size: int = 8
    ) -> None:
        if not 64 <= max_length <= 8192 or not 1 <= batch_size <= 64:
            raise ValueError("Cross-encoder inference bounds invalid")
        self._model_name, self._model = model_name, None
        self.include_title, self.max_length, self.batch_size = include_title, max_length, batch_size

    async def rerank(self, *, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        return await asyncio.to_thread(self._rerank_sync, query, candidates, limit)

    def _rerank_sync(self, query: str, candidates: list[RetrievalCandidate], limit: int) -> list[RetrievalCandidate]:
        if not candidates:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name, max_length=self.max_length)
        passages = [
            (f"{item.title}\n{item.content}" if self.include_title and item.title else item.content)
            for item in candidates
        ]
        scores = self._model.predict(
            [(query, passage) for passage in passages], batch_size=self.batch_size, show_progress_bar=False
        )
        if len(scores) != len(candidates) or not all(math.isfinite(float(score)) for score in scores):
            raise ValueError("Cross-encoder returned invalid scores")
        ranked = sorted(
            (replace(item, reranker_score=float(score)) for item, score in zip(candidates, scores)),
            key=lambda item: (-(item.reranker_score or 0.0), item.chunk_id),
        )[:limit]
        return [replace(item, final_rank=rank) for rank, item in enumerate(ranked, start=1)]
