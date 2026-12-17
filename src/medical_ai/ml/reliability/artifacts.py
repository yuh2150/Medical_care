from __future__ import annotations

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


def _canonical_hash(payload: dict) -> str:
    clean = {key: value for key, value in payload.items() if key != "artifact_sha256"}
    return sha256(json.dumps(clean, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha256(value: str, field: str) -> str:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True)
class CalibrationArtifact:
    artifact_version: str
    artifact_sha256: str
    model_sha256: str
    preprocessing_sha256: str
    preprocessing_version: str
    class_labels: tuple[str, ...]
    temperature: float
    validation_manifest_sha256: str
    validation_count: int
    validation_ece_before: float
    validation_ece_after: float
    validation_brier_before: float
    validation_brier_after: float
    fit_split: str = "validation"

    @classmethod
    def load(cls, path: str | Path) -> CalibrationArtifact:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("artifact_type") != "temperature_scaling":
            raise ValueError("Unsupported calibration artifact schema")
        if (
            payload.get("fit_split") not in {"validation", "calibration"}
            or payload.get("leakage_check_passed") is not True
        ):
            raise ValueError("Calibration artifact was not fit on an approved leakage-free validation split")
        expected = _canonical_hash(payload)
        if payload.get("artifact_sha256") != expected:
            raise ValueError("Calibration artifact integrity check failed")
        labels = payload.get("class_labels")
        temperature = payload.get("temperature")
        count = payload.get("validation_count")
        if not isinstance(labels, list) or len(labels) < 2 or len(set(labels)) != len(labels):
            raise ValueError("Calibration class mapping is invalid")
        if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or not 0.05 <= temperature <= 20:
            raise ValueError("Calibration temperature is outside the supported range")
        if not isinstance(count, int) or count < len(labels) * 2:
            raise ValueError("Calibration validation set is too small")
        metrics = payload.get("validation_metrics", {})
        return cls(
            fit_split=payload["fit_split"],
            artifact_version=str(payload["artifact_version"]),
            artifact_sha256=expected,
            model_sha256=_sha256(payload["model_sha256"], "model_sha256"),
            preprocessing_sha256=_sha256(payload["preprocessing_sha256"], "preprocessing_sha256"),
            preprocessing_version=str(payload["preprocessing_version"]),
            class_labels=tuple(labels),
            temperature=float(temperature),
            validation_manifest_sha256=_sha256(
                payload["validation_manifest_sha256"],
                "validation_manifest_sha256",
            ),
            validation_count=count,
            validation_ece_before=float(metrics["ece_before"]),
            validation_ece_after=float(metrics["ece_after"]),
            validation_brier_before=float(metrics["brier_before"]),
            validation_brier_after=float(metrics["brier_after"]),
        )

    def compatible(
        self, *, model_sha256: str, preprocessing_sha256: str, preprocessing_version: str, class_labels: list[str]
    ) -> bool:
        return (
            self.model_sha256 == model_sha256
            and self.preprocessing_sha256 == preprocessing_sha256
            and self.preprocessing_version == preprocessing_version
            and self.class_labels == tuple(class_labels)
        )


@dataclass(frozen=True, slots=True)
class OodThresholdArtifact:
    artifact_version: str
    artifact_sha256: str
    model_sha256: str
    calibration_artifact_sha256: str
    preprocessing_sha256: str
    method: str
    threshold: float
    in_distribution_manifest_sha256: str
    ood_manifest_sha256: str

    @classmethod
    def load(cls, path: str | Path) -> OodThresholdArtifact:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("artifact_type") != "ood_threshold":
            raise ValueError("Unsupported OOD artifact schema")
        if (
            payload.get("threshold_split") != "ood_validation"
            or payload.get("external_ood_validated") is not True
            or payload.get("method") != "msp"
        ):
            raise ValueError("OOD threshold lacks approved external validation provenance")
        expected = _canonical_hash(payload)
        if payload.get("artifact_sha256") != expected:
            raise ValueError("OOD artifact integrity check failed")
        threshold = payload.get("threshold")
        if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold < 1:
            raise ValueError("OOD threshold is invalid")
        if int(payload.get("in_distribution_count", 0)) < 20 or int(payload.get("ood_count", 0)) < 20:
            raise ValueError("OOD validation cohorts are too small")
        return cls(
            artifact_version=str(payload["artifact_version"]),
            artifact_sha256=expected,
            model_sha256=_sha256(payload["model_sha256"], "model_sha256"),
            calibration_artifact_sha256=_sha256(
                payload["calibration_artifact_sha256"],
                "calibration_artifact_sha256",
            ),
            preprocessing_sha256=_sha256(payload["preprocessing_sha256"], "preprocessing_sha256"),
            method="msp",
            threshold=float(threshold),
            in_distribution_manifest_sha256=_sha256(
                payload["in_distribution_manifest_sha256"],
                "in_distribution_manifest_sha256",
            ),
            ood_manifest_sha256=_sha256(payload["ood_manifest_sha256"], "ood_manifest_sha256"),
        )

    def compatible(self, *, model_sha256: str, calibration_sha256: str, preprocessing_sha256: str) -> bool:
        return (
            self.model_sha256 == model_sha256
            and self.calibration_artifact_sha256 == calibration_sha256
            and self.preprocessing_sha256 == preprocessing_sha256
        )


def finalize_artifact(payload: dict) -> dict:
    """Attach a deterministic content hash after all provenance fields are present."""
    result = dict(payload)
    result["artifact_sha256"] = _canonical_hash(result)
    return result
