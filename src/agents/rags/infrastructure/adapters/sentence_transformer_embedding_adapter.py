from __future__ import annotations

from sentence_transformers import SentenceTransformer

from src.agents.rags.domain.exceptions import EmbeddingError
from src.agents.rags.domain.interfaces import EmbeddingProviderPort


class SentenceTransformerEmbeddingAdapter(EmbeddingProviderPort):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 64) -> None:
        self._model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        try:
            vectors = self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=False, normalize_embeddings=True)
            return [vector.tolist() for vector in vectors]
        except Exception as exc:
            raise EmbeddingError(f"Embedding failed with model '{self._model_name}'") from exc
