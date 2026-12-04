from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReliabilityDecision:
    status: str
    reasons: tuple[str, ...]
    requires_review: bool = True


class VisionReliabilityPolicy:
    version = "vision-reliability-v1"

    @classmethod
    def decide(cls, *, model_available: bool = True, image_valid: bool = True,
               supported_modality: bool = True, calibration_available: bool = False,
               ood_validated: bool = False, is_ood: bool | None = None,
               confidence_accepted: bool | None = None) -> ReliabilityDecision:
        reasons: list[str] = []
        if not model_available:
            return ReliabilityDecision("MODEL_UNAVAILABLE", ("MODEL_UNAVAILABLE",))
        if not image_valid:
            return ReliabilityDecision("INVALID_IMAGE", ("INVALID_IMAGE",))
        if not supported_modality:
            return ReliabilityDecision("OUT_OF_SCOPE", ("UNSUPPORTED_MODALITY",))
        if not calibration_available:
            reasons.append("CALIBRATION_UNAVAILABLE")
        if not ood_validated:
            reasons.append("OOD_NOT_VALIDATED")
        elif is_ood:
            reasons.append("OUT_OF_SCOPE")
        if confidence_accepted is False:
            reasons.append("LOW_CONFIDENCE")
        reasons.append("REVIEW_REQUIRED")
        return ReliabilityDecision("ABSTAINED" if len(reasons) > 1 else "PREDICTED", tuple(reasons))
