from __future__ import annotations

from src.agents.rags.application.models import IngestionRequest
from src.agents.rags.orchestration.ingestion_entrypoint import build_request, build_use_case


class RagIngestionService:
    """Backward-compatible facade for full RAG ingestion."""

    def run(self, request: IngestionRequest) -> dict:
        use_case = build_use_case(request)
        result = use_case.run(request)
        return result.model_dump()

    def run_from_params(self, params: dict | None = None) -> dict:
        request = build_request(params)
        return self.run(request=request)