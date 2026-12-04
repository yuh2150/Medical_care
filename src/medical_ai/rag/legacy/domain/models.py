from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True, frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class RetrievedChunk:
    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class ChatAnswer:
    answer: str
    contexts: list[RetrievedChunk] = field(default_factory=list)


@dataclass(slots=True, frozen=True)
class IngestionSummary:
    run_id: str
    status: str
    collection_name: str
    tenant_id: str
    total_documents: int
    total_chunks: int
    indexed_chunks: int
    started_at_utc: datetime
    finished_at_utc: datetime

    @property
    def duration_seconds(self) -> float:
        return (self.finished_at_utc - self.started_at_utc).total_seconds()


def utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)
