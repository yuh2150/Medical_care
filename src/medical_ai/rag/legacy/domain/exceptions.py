from __future__ import annotations


class RagIngestionError(Exception):
    """Base exception for RAG ingestion domain failures."""


class ConfigResolutionError(RagIngestionError):
    """Raised when ingestion configuration is invalid or incomplete."""


class DatasetSourceError(RagIngestionError):
    """Raised when source documents cannot be resolved or downloaded."""


class DocumentProcessingError(RagIngestionError):
    """Raised when loading, parsing, or chunking documents fails."""


class EmbeddingError(RagIngestionError):
    """Raised when embedding generation fails."""


class VectorStoreError(RagIngestionError):
    """Raised when vector index operations fail."""


class MetadataPersistenceError(RagIngestionError):
    """Raised when ingestion metadata cannot be persisted."""
