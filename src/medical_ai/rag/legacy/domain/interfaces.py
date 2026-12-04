from __future__ import annotations

from abc import ABC, abstractmethod

from .models import DocumentChunk, RetrievedChunk


class DatasetSourcePort(ABC):
    @abstractmethod
    def resolve(self, dataset_name: str, target_folder: str) -> list[str]:
        """Return local file paths for documents to ingest."""


class DocumentChunkerPort(ABC):
    @abstractmethod
    def chunk_documents(self, file_paths: list[str], batch_size: int) -> list[DocumentChunk]:
        """Parse and split source documents into chunks."""


class EmbeddingProviderPort(ABC):
    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return vector embeddings for each input text."""


class VectorStorePort(ABC):
    @abstractmethod
    def collection_exists(self, collection_name: str) -> bool:
        """Return whether a target collection exists."""

    @abstractmethod
    def ensure_collection(self, collection_name: str) -> None:
        """Ensure target collection exists."""

    @abstractmethod
    def upsert_chunks(self, collection_name: str, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> int:
        """Upsert chunks with embeddings into the vector index and return indexed count."""


class IngestionMetadataRepositoryPort(ABC):
    @abstractmethod
    def is_completed(self, run_key: str) -> bool:
        """Return whether the run key is already marked as completed."""

    @abstractmethod
    def save_summary(self, run_key: str, summary: dict) -> str:
        """Persist summary payload and return persisted path."""


class RetrieverPort(ABC):
    @abstractmethod
    def retrieve(
        self,
        *,
        collection_name: str,
        tenant_id: str,
        question: str,
        top_k: int,
        min_score: float,
    ) -> list[RetrievedChunk]:
        """Return ranked contexts for a question."""


class LLMGeneratorPort(ABC):
    @abstractmethod
    def generate_answer(
        self,
        *,
        question: str,
        contexts: list[RetrievedChunk],
        tenant_id: str,
    ) -> str:
        """Generate an answer from retrieved contexts."""
