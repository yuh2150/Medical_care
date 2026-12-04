from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from medical_ai.ml.domain.models import PredictionResult


@dataclass(frozen=True, slots=True)
class SkinAnalysisResult:
    inference_id: str
    status: Literal["PREDICTED", "ABSTAINED", "OUT_OF_SCOPE", "INVALID_IMAGE", "MODEL_UNAVAILABLE"]
    prediction: PredictionResult | None
    gradcam_artifact_id: str | None
    explanation_status: Literal["AVAILABLE", "EXPLANATION_UNAVAILABLE"]
    requires_review: bool
    warnings: tuple[str, ...]
    artifact_revision: int = 1

    def to_dict(self) -> dict:
        payload = asdict(self)
        if self.prediction is not None:
            payload["prediction"] = self.prediction.to_public_dict()
        return payload
