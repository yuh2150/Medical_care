from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, Generic, Optional, TypeVar, Union

from .errors import ErrorCode

T = TypeVar("T")


@dataclass(slots=True)
class ArtifactRef:
    """Typed artifact pointer supporting local paths and remote URIs."""

    name: str
    uri: str
    kind: str = "generic"


@dataclass(slots=True)
class MetricSet:
    """Structured metric bundle for stage outputs."""

    values: Dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class RunContext:
    """Minimal execution metadata to correlate stage outputs."""

    run_id: str
    stage: str
    env: str = "dev"


@dataclass(slots=True)
class StageResult(Generic[T]):
    """Unified typed I/O contract for pipeline stages."""

    stage: str
    success: bool
    payload: Optional[T] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    artifacts: Dict[str, Union[str, ArtifactRef]] = field(default_factory=dict)
    message: str = ""
    error_code: Optional[ErrorCode] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    run_context: Optional[RunContext] = None

    @staticmethod
    def now() -> str:
        return datetime.now(timezone.utc).isoformat()
