from __future__ import annotations

from src.agents.rags.infrastructure.adapters.json_metadata_repository import JsonMetadataRepository


class ChunkStorageService:
    """Compatibility facade to persist ingestion metadata."""

    def __init__(self, base_dir: str = "artifacts/reports/rag_ingestion") -> None:
        self._repo = JsonMetadataRepository(base_dir=base_dir)

    def is_completed(self, run_key: str) -> bool:
        return self._repo.is_completed(run_key)

    def save_summary(self, run_key: str, summary: dict) -> str:
        return self._repo.save_summary(run_key=run_key, summary=summary)