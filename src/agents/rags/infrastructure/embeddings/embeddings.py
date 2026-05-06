from typing import List

import numpy as np
import torch
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer


class EmbeddingService(Embeddings):
    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        batch_size: int = 64,
    ):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedding_model = SentenceTransformer(model_name).to(device)
        self.batch_size = batch_size

    def embed_query(self, text: str) -> List[float]:
        """Embed a single text (normalized vector) and return as list."""
        vector = self.embedding_model.encode(text, normalize_embeddings=True)
        return np.array(vector).tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts (normalized vectors) and return as list of lists."""
        all_vectors = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_vectors = self.embedding_model.encode(batch_texts, normalize_embeddings=True)
            all_vectors.extend(np.array(batch_vectors).tolist())
        return all_vectors

# Lazy initialization could be better, but we keep this for backwards compatibility
embedding_service = EmbeddingService()
