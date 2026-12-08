from __future__ import annotations

import json
from os import close
from pathlib import Path
from tempfile import mkstemp

from medical_ai.rag.application.ports import OcrPort


class PaddleOcrFallback(OcrPort):
    """OCR fallback used only after Docling returns insufficient text."""

    def __init__(self, *, language: str = "en") -> None:
        self._language = language
        self._ocr = None

    def extract_text(self, *, content: bytes, source_name: str) -> str:
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as exc:  # pragma: no cover - environment-specific optional accelerator
                raise RuntimeError("PaddleOCR is required when OCR fallback is triggered") from exc
            self._ocr = PaddleOCR(lang=self._language, use_doc_orientation_classify=False, use_doc_unwarping=False)
        suffix = Path(source_name).suffix or ".bin"
        descriptor, source_path = mkstemp(suffix=suffix)
        close(descriptor)
        try:
            Path(source_path).write_bytes(content)
            result = list(self._ocr.predict(source_path))
        finally:
            Path(source_path).unlink(missing_ok=True)
        values: list[str] = []
        for page in result:
            payload = page.json if hasattr(page, "json") else page
            if callable(payload):
                payload = payload()
            if isinstance(payload, str):
                payload = json.loads(payload)
            if isinstance(payload, dict):
                payload = payload.get("res", payload)
            if isinstance(payload, dict):
                values.extend(str(value) for value in payload.get("rec_texts", []) if value)
        return "\n".join(values)
