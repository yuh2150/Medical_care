from __future__ import annotations

import json
from pathlib import Path

from src.agents.rags.domain.exceptions import MetadataPersistenceError
from src.agents.rags.domain.interfaces import IngestionMetadataRepositoryPort


class JsonMetadataRepository(IngestionMetadataRepositoryPort):
    def __init__(self, base_dir: str = "artifacts/reports/rag_ingestion") -> None:
        self._base = Path(base_dir)
        self._base.mkdir(parents=True, exist_ok=True)

    def is_completed(self, run_key: str) -> bool:
        path = self._base / f"{run_key}.json"
        if not path.exists():
            return False

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            return payload.get("status") == "completed"
        except Exception:
            return False

    def save_summary(self, run_key: str, summary: dict) -> str:
        path = self._base / f"{run_key}.json"
        try:
            path.write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")
            return str(path)
        except Exception as exc:
            raise MetadataPersistenceError(f"Failed to persist ingestion summary '{path}'") from exc
