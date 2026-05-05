from __future__ import annotations

from src.agents.rags.infrastructure.adapters.simple_document_chunker_adapter import (
    SimpleDocumentChunkerAdapter,
)


class LoadAndChunkService:
    """Compatibility facade for document parsing + chunking."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100) -> None:
        self._chunker = SimpleDocumentChunkerAdapter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def read_and_chunk(self, files: str | list[str], batch_size: int = 64):
        if isinstance(files, str):
            files = [files]
        return self._chunker.chunk_documents(file_paths=files, batch_size=batch_size)