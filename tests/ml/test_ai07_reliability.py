from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from medical_ai.ml.infrastructure.skin_artifacts import SkinArtifactStore
from medical_ai.ml.reliability.artifacts import (
    CalibrationArtifact,
    OodThresholdArtifact,
    finalize_artifact,
)
from medical_ai.ml.reliability.calibration import calibration_metrics, fit_temperature
from medical_ai.ml.reliability.dataset_audit import audit_manifests
from medical_ai.ml.reliability.evaluation import evaluate_ood, prediction_drift, selective_risk
from medical_ai.ml.reliability.policy import VisionReliabilityPolicy


class MemoryStore:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}

    def put_bytes(self, data: bytes, key: str, *, content_type: str | None = None) -> str:
        uri = f"s3://test/{key}"
        self.items[uri] = data
        return uri

    def get_bytes(self, uri: str) -> bytes:
        return self.items[uri]

    def exists(self, uri: str) -> bool:
        return uri in self.items

    @staticmethod
    def uri_for_key(key: str) -> str:
        return f"s3://test/{key}"

    def delete(self, uri: str) -> None:
        self.items.pop(uri, None)


def _calibration_payload() -> dict:
    return finalize_artifact({
        "schema_version": 1,
        "artifact_type": "temperature_scaling",
        "artifact_version": "calibration-v1",
        "model_sha256": "a" * 64,
        "preprocessing_sha256": "b" * 64,
        "preprocessing_version": "imagenet-224-v1",
        "class_labels": ["a", "b"],
        "temperature": 1.7,
        "fit_split": "validation",
        "leakage_check_passed": True,
        "validation_manifest_sha256": "c" * 64,
        "validation_count": 20,
        "validation_metrics": {
            "ece_before": 0.3, "ece_after": 0.1,
            "brier_before": 0.4, "brier_after": 0.2,
        },
    })


def test_temperature_scaling_uses_valid_multiclass_validation_data():
    labels = np.tile(np.arange(3), 20)
    logits = np.full((len(labels), 3), -4.0)
    logits[np.arange(len(labels)), labels] = 8.0
    logits[::5] = logits[::5, ::-1]
    before = calibration_metrics(logits, labels)
    temperature = fit_temperature(logits, labels)
    after = calibration_metrics(logits, labels, temperature=temperature)
    assert 0.05 <= temperature <= 20
    assert after["nll"] < before["nll"]


def test_invalid_calibration_set_is_rejected():
    with pytest.raises(ValueError, match="every class"):
        fit_temperature(np.ones((10, 3)), np.zeros(10, dtype=int))
    with pytest.raises(ValueError, match="invalid values"):
        fit_temperature(np.array([[np.nan, 0], [0, 1], [1, 0], [0, 1]]), np.array([0, 1, 0, 1]))


def test_calibration_artifact_integrity_and_model_compatibility(tmp_path: Path):
    payload = _calibration_payload()
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    artifact = CalibrationArtifact.load(path)
    assert artifact.compatible(
        model_sha256="a" * 64, preprocessing_sha256="b" * 64,
        preprocessing_version="imagenet-224-v1", class_labels=["a", "b"],
    )
    assert not artifact.compatible(
        model_sha256="d" * 64, preprocessing_sha256="b" * 64,
        preprocessing_version="imagenet-224-v1", class_labels=["a", "b"],
    )
    payload["temperature"] = 0.9
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        CalibrationArtifact.load(path)


def test_ood_threshold_requires_external_validation_provenance(tmp_path: Path):
    payload = finalize_artifact({
        "schema_version": 1, "artifact_type": "ood_threshold", "artifact_version": "ood-v1",
        "model_sha256": "a" * 64, "calibration_artifact_sha256": "b" * 64,
        "preprocessing_sha256": "c" * 64, "method": "msp", "threshold": 0.55,
        "threshold_split": "ood_validation", "external_ood_validated": True,
        "in_distribution_manifest_sha256": "d" * 64, "ood_manifest_sha256": "e" * 64,
        "in_distribution_count": 40, "ood_count": 40,
    })
    path = tmp_path / "ood.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert OodThresholdArtifact.load(path).threshold == 0.55
    payload["external_ood_validated"] = False
    payload = finalize_artifact(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        OodThresholdArtifact.load(path)


def test_ood_benchmark_and_selective_risk_require_real_cohorts():
    in_scores = np.linspace(0.6, 0.95, 40)
    out_scores = np.linspace(0.05, 0.5, 40)
    result = evaluate_ood(in_scores, out_scores)
    assert result["auroc"] == pytest.approx(1.0)
    assert result["fpr_at_tpr95"] == 0
    with pytest.raises(ValueError, match="at least 20"):
        evaluate_ood(in_scores[:5], out_scores[:5])
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.4, 0.6], [0.55, 0.45]])
    curve = selective_risk(probs, np.array([0, 0, 1, 1]), coverages=(1.0, 0.5))
    assert curve[1]["risk"] <= curve[0]["risk"]


def test_abstention_policy_is_fail_closed_and_review_cannot_override():
    unavailable = VisionReliabilityPolicy.decide()
    assert unavailable.status == "ABSTAINED"
    assert unavailable.reasons == (
        "CALIBRATION_UNAVAILABLE", "OOD_NOT_VALIDATED", "REVIEW_REQUIRED",
    )
    ood = VisionReliabilityPolicy.decide(
        calibration_available=True, ood_validated=True, is_ood=True,
    )
    assert ood.status == "ABSTAINED" and "OUT_OF_SCOPE" in ood.reasons
    approved = VisionReliabilityPolicy.decide(
        calibration_available=True, ood_validated=True, is_ood=False,
    )
    assert approved.status == "PREDICTED" and approved.requires_review


def test_prediction_drift_calculation_has_no_fake_threshold():
    same = prediction_drift(np.array([10, 20, 30]), np.array([10, 20, 30]))
    shifted = prediction_drift(np.array([10, 20, 30]), np.array([30, 20, 10]))
    assert same["jensen_shannon_divergence"] == pytest.approx(0)
    assert shifted["jensen_shannon_divergence"] > 0
    assert "passed" not in shifted


def test_manifests_are_blocked_by_lesion_leakage(tmp_path):
    if os.environ.get("MEDICALCARE_TEST_AUDITED_ASSETS") == "true":
        root, expected_overlap = Path("artifacts/data_transformation"), 374
    else:
        # An isolated overlap fixture tests the same gate without shipping the medical dataset.
        root, expected_overlap = tmp_path / "synthetic-manifests", 1
        image = tmp_path / "synthetic-image.bin"
        image.write_bytes(b"synthetic fixture; audit only checks file existence")
        for split, group in (("train", "shared"), ("val", "shared"), ("test", "independent")):
            directory = root / split
            directory.mkdir(parents=True)
            (directory / "manifest.csv").write_text(
                f'image_id,dx,image_path,lesion_id\n{split},nv,"{image}",{group}\n', encoding="utf-8",
            )
    audit = audit_manifests(root)
    assert audit["files_complete"]
    assert not audit["leakage_check_passed"]
    assert not audit["calibration_eligible"]
    assert audit["group_overlap"]["train_val"]["count"] == expected_overlap


def test_tenant_artifact_retention_and_deletion():
    store = MemoryStore()
    artifacts = SkinArtifactStore(store, retention_days=1)
    artifact_id = artifacts.put_gradcam(
        tenant_id="tenant-a", inference_id="inference", image_hash="a" * 64,
        model_hash="b" * 64, png=b"png",
    )
    assert not artifacts.delete_gradcam(tenant_id="tenant-b", artifact_id=artifact_id)
    metadata_uri = next(uri for uri in store.items if uri.endswith("metadata.json"))
    metadata = json.loads(store.items[metadata_uri])
    metadata["expires_at"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    store.items[metadata_uri] = json.dumps(metadata).encode()
    assert artifacts.get_gradcam(tenant_id="tenant-a", artifact_id=artifact_id) is None
    assert artifacts.delete_gradcam(tenant_id="tenant-a", artifact_id=artifact_id)
    assert not store.items
