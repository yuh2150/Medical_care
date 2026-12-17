from __future__ import annotations

import math

from medical_ai.rag.application.ports import EmbeddingPort
from medical_ai.rag.infrastructure.openai_config import openai_base_url


class OpenAiCompatibleEmbedding(EmbeddingPort):
    """One gateway model for indexing and queries; validate and normalize every vector.

    No fallback to a different model or direct provider: that would mix vector spaces.
    """

    def __init__(self, *, model: str, api_key: str, base_url: str, dimensions: int = 1024):
        if not model.strip() or not api_key or dimensions < 1:
            raise ValueError("Embedding model, Virtual Key and positive dimension are required")
        self.model_name = "litellm/" + model
        self._model = model
        self._api_key = api_key
        self._base_url = openai_base_url(base_url)
        self._dimensions = dimensions
        self._client = None

    def _get_client(self):
        if self._client is None:
            import httpx

            self._client = httpx.Client(
                base_url=self._base_url + "/", timeout=60.0, trust_env=False,
                headers={"Authorization": "Bearer " + self._api_key},
            )
        return self._client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        import httpx

        if not texts:
            return []
        vectors = []
        for start in range(0, len(texts), 32):
            batch = texts[start:start + 32]
            try:
                # Send only standard required fields. The OpenAI SDK auto-adds encoding_format,
                # which this gateway's Ollama route rejects even for float output.
                response = self._get_client().post("embeddings", json={"model": self._model, "input": batch})
                response.raise_for_status()
            except httpx.HTTPError:
                # Gateway/provider errors can contain request text or credential details.
                raise RuntimeError("Embedding gateway request failed; no fallback was attempted") from None
            try:
                items = sorted(response.json()["data"], key=lambda item: item["index"])
                indices = [item["index"] for item in items]
            except (ValueError, KeyError, TypeError):
                raise RuntimeError("Embedding gateway returned an invalid response") from None
            if indices != list(range(len(batch))):
                raise RuntimeError("Embedding gateway returned invalid batch indices")
            for item in items:
                vector = item.get("embedding")
                if (not isinstance(vector, list) or len(vector) != self._dimensions
                        or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector)):
                    raise RuntimeError("Embedding gateway returned invalid dimensions or non-finite values")
                norm = math.sqrt(sum(value * value for value in vector))
                if not math.isfinite(norm) or norm <= 0:
                    raise RuntimeError("Embedding gateway returned an invalid vector norm")
                vectors.append([value / norm for value in vector])
        return vectors

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
