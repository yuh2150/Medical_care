from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


class JobPersistenceConflict(Exception):
    """A job write collided with an existing unique identifier."""


@dataclass(frozen=True)
class InferenceJob:
    job_id: str
    status: str
    input_uri: str
    created_at: datetime
    updated_at: datetime
    tenant_id: str | None = None
    owner_id: str | None = None
    predictions: dict[str, Any] | None = None
    report_uri: str | None = None
    error_message: str | None = None
    idempotency_hash: str | None = None
    request_hash: str | None = None
    attempt_count: int = 0
