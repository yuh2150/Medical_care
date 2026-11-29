from __future__ import annotations

from medical_ai.rag.application.ports import EmbeddingPort


class BgeM3Embedding(EmbeddingPort):
    """The only embedding adapter used for both index and query vectors."""

    model_name = "BAAI/bge-m3"

    def __init__(self, *, model_name: str = model_name) -> None:
        self.model_name = model_name
        self._model = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model
