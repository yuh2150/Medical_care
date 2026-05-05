from __future__ import annotations

from src.agents.rags.infrastructure.adapters.sentence_transformer_embedding_adapter import (
    SentenceTransformerEmbeddingAdapter,
)


class EmbeddingFactory:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._model_name = model_name

    def create(self) -> SentenceTransformerEmbeddingAdapter:
        return SentenceTransformerEmbeddingAdapter(model_name=self._model_name)