from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from os import close
from pathlib import Path
from tempfile import mkstemp

from medical_ai.rag.application.ports import DocumentParserPort
from medical_ai.rag.domain.models import ParsedDocument


class DoclingDocumentParser(DocumentParserPort):
    """Docling parser with delayed imports so API boot has no model side effects."""

    def parse(self, *, content: bytes, source_name: str) -> ParsedDocument:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:  # pragma: no cover - dependency availability is deployment-specific
            raise RuntimeError("Docling is required for the canonical RAG ingestion runtime") from exc

        suffix = Path(source_name).suffix or ".bin"
        descriptor, source_path = mkstemp(suffix=suffix)
        close(descriptor)
        try:
            Path(source_path).write_bytes(content)
            result = DocumentConverter().convert(source_path)
        finally:
            Path(source_path).unlink(missing_ok=True)
        document = result.document
        page_numbers = sorted(document.pages)
        pages = tuple(
            document.export_to_markdown(page_no=page_number).strip()
            for page_number in page_numbers
        )
        pages = tuple(page for page in pages if page)
        text = "\f".join(pages) if pages else document.export_to_markdown()
        return ParsedDocument(
            text=text,
            parser_name="docling",
            parser_version=self._version(),
            pages=pages,
        )

    @staticmethod
    def _version() -> str:
        try:
            return version("docling")
        except PackageNotFoundError:  # pragma: no cover - defensive metadata fallback
            return "unknown"
