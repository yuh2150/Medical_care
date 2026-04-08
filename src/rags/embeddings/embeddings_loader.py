from __future__ import annotations

import torch
from transformers import AutoTokenizer
from langchain_huggingface import HuggingFaceEmbeddings

from src.core.errors import EmbeddingInitializationError
from src.logs.logger import logger


class EmbeddingLoader:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def get_device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load_tokenizer(self):
        try:
            logger.info("Loading tokenizer: %s", self.model_name)
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            return tokenizer
        except Exception as exc:
            logger.exception("Failed to load tokenizer: %s", self.model_name)
            raise EmbeddingInitializationError(
                f"Failed to load tokenizer '{self.model_name}'"
            ) from exc

    def load_embeddings(self) -> HuggingFaceEmbeddings:
        device = self.get_device()

        try:
            logger.info(
                "Loading embeddings model: %s on device=%s",
                self.model_name,
                device,
            )
            embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": device},
            )
            return embeddings
        except Exception as exc:
            logger.exception("Failed to load embeddings model: %s", self.model_name)
            raise EmbeddingInitializationError(
                f"Failed to load embeddings '{self.model_name}'"
            ) from exc