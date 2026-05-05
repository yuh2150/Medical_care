from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from pypdf import PdfReader

from src.agents.rags.domain.exceptions import DocumentProcessingError
from src.agents.rags.domain.interfaces import DocumentChunkerPort
from src.agents.rags.domain.models import DocumentChunk


class SimpleDocumentChunkerAdapter(DocumentChunkerPort):
    """Simple chunker suitable for batch ingestion and local testing."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def chunk_documents(self, file_paths: list[str], batch_size: int) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for file_path in file_paths:
            try:
                text = self._read_text(file_path)
                chunks.extend(self._chunk_text(file_path=file_path, text=text, batch_size=batch_size))
            except Exception as exc:
                raise DocumentProcessingError(f"Failed to process document: {file_path}") from exc
        return chunks

    def _read_text(self, file_path: str) -> str:
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix in {".txt", ".md"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        if suffix == ".pdf":
            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)

        raise DocumentProcessingError(f"Unsupported file format: {suffix}")

    def _chunk_text(self, file_path: str, text: str, batch_size: int) -> list[DocumentChunk]:
        if not text.strip():
            return []

        window = max(self._chunk_size, 200)
        overlap = min(self._chunk_overlap, window // 2)
        step = max(window - overlap, 1)

        rows: list[DocumentChunk] = []
        for i in range(0, len(text), step):
            content = text[i : i + window].strip()
            if not content:
                continue
            row = DocumentChunk(
                chunk_id=str(uuid4()),
                document_id=Path(file_path).name,
                content=content,
                metadata={
                    "source_path": file_path,
                    "char_start": i,
                    "char_end": i + len(content),
                    "tenant_batch": batch_size,
                },
            )
            rows.append(row)
        return rows
