from __future__ import annotations

from typing import Protocol

from medical_ai.documents.domain.models import DocumentAnalysis


class DocumentAnalysisStorePort(Protocol):
    def put_source(
        self, *, tenant_id: str, document_id: str, source_name: str,
        content: bytes, content_type: str,
    ) -> str: ...

    def put(self, analysis: DocumentAnalysis) -> str: ...

    def get(self, *, tenant_id: str, document_id: str) -> DocumentAnalysis | None: ...
