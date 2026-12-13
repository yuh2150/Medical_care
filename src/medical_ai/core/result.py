from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime

from medical_ai.core.errors import ErrorCode


@dataclass(slots=True)
class ArtifactRef:
    """Typed artifact pointer supporting local paths and remote URIs."""

    name: str
    uri: str
    kind: str = "generic"


@dataclass(slots=True)
class MetricSet:
    """Structured metric bundle for stage outputs."""

    values: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class RunContext:
    """Minimal execution metadata to correlate stage outputs."""

    run_id: str
    stage: str
    env: str = "dev"


@dataclass(slots=True)
class StageResult[T]:
    """Unified typed I/O contract for pipeline stages."""

    stage: str
    success: bool
    payload: T | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str | ArtifactRef] = field(default_factory=dict)
    message: str = ""
    error_code: ErrorCode | None = None
    started_at: str | None = None
    finished_at: str | None = None
    run_context: RunContext | None = None

    @staticmethod
    def now() -> str:
        return datetime.now(UTC).isoformat()
