from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Literal


@dataclass(frozen=True, slots=True)
class ImageInput:
    """One image source accepted by the application inference use case."""

    kind: Literal["bytes", "local_path", "object_uri"]
    value: bytes | str
    filename: str = "image.bin"
    content_type: str | None = None

    @classmethod
    def from_bytes(cls, data: bytes, *, filename: str, content_type: str | None = None) -> ImageInput:
        return cls(kind="bytes", value=data, filename=filename, content_type=content_type)

    @classmethod
    def from_local_path(cls, path: str) -> ImageInput:
        return cls(kind="local_path", value=path, filename=path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1])

    @classmethod
    def from_object_uri(cls, uri: str) -> ImageInput:
        return cls(kind="object_uri", value=uri, filename=uri.rsplit("/", 1)[-1])


@dataclass(frozen=True, slots=True)
class ResolvedImage:
    local_path: str
    source_uri: str | None
    filename: str


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    name: str
    uri: str
    version: str | None = None
    alias: str | None = None


@dataclass(frozen=True, slots=True)
class PredictionResult:
    predicted_class: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    model: ModelIdentity = field(default_factory=lambda: ModelIdentity(name="unknown", uri="unknown"))
    inference_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    request_id: str | None = None
    duration_ms: float | None = None
    raw_model_score: float | None = None
    calibrated_confidence: float | None = None
    calibration_status: str = "CALIBRATION_UNAVAILABLE"
    status: Literal["PREDICTED", "ABSTAINED", "OUT_OF_SCOPE", "INVALID_IMAGE", "MODEL_UNAVAILABLE"] = "PREDICTED"
    abstained: bool = False
    abstention_reason: str | None = None
    model_artifact_hash: str | None = None
    preprocessing_version: str | None = None
    preprocessing_artifact_hash: str | None = None
    ood_status: str = "OOD_NOT_VALIDATED"
    ood_score: float | None = None
    reliability_policy_version: str = "vision-reliability-v1"
    abstention_reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    auxiliary_predictions: dict = field(default_factory=dict)
    class_details: list[dict] = field(default_factory=list)
    uncertainty: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["model"]["model_name"] = payload["model"].pop("name")
        payload["model"]["model_uri"] = payload["model"].pop("uri")
        payload["inference_timestamp"] = self.inference_timestamp.isoformat()
        return payload

    def to_public_dict(self) -> dict:
        """Return provenance without leaking an internal filesystem or registry URI."""
        payload = self.to_dict()
        payload["model"].pop("model_uri", None)
        return payload
