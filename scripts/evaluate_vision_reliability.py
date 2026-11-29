from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np

from medical_ai.ml.reliability.artifacts import finalize_artifact
from medical_ai.ml.reliability.calibration import calibration_metrics, fit_temperature
from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256
from medical_ai.ml.reliability.evaluation import evaluate_classification, evaluate_ood, selective_risk


def _load_predictions(path: str, expected_rows: int) -> tuple[np.ndarray, np.ndarray]:
    payload = np.load(path, allow_pickle=False)
    logits = payload["logits"]
    labels = payload["labels"]
    if len(labels) != expected_rows:
        raise ValueError("Prediction rows do not match the audited manifest")
    return logits, labels


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and calibrate the governed HAM10000 vision artifact")
    parser.add_argument("--manifests-root", default="artifacts/data_transformation")
    parser.add_argument("--checkpoint", default="artifacts/experiments/vit_ham10000/model_best.pt")
    parser.add_argument("--preprocessing", default="artifacts/experiments/vit_ham10000/inference_metadata.json")
    parser.add_argument("--validation-predictions")
    parser.add_argument("--test-predictions")
    parser.add_argument("--ood-validation-scores")
    parser.add_argument("--ood-manifest")
    parser.add_argument("--output-dir", default="artifacts/reports/ai07")
    args = parser.parse_args()

    output = Path(args.output_dir)
    audit = audit_manifests(args.manifests_root)
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset_audit": audit,
        "model_sha256": file_sha256(args.checkpoint),
        "preprocessing_sha256": file_sha256(args.preprocessing),
        "calibration": {"status": "BLOCKED"},
        "ood": {"status": "OOD_NOT_VALIDATED"},
        "drift": {
            "status": "BLOCKED",
            "reason": "approved_prediction_reference_distribution_not_available",
        },
        "gradcam_faithfulness": {
            "status": "BLOCKED",
            "reason": "leakage_free_evaluation_cohort_required",
        },
    }
    if not audit["calibration_eligible"]:
        report["calibration"]["reason"] = "split_leakage_or_missing_files"
        report["ood"]["reason"] = "external_ood_validation_not_available"
        _write_json(output / "evaluation_report.json", report)
        return 2
    if not args.validation_predictions or not args.test_predictions:
        report["calibration"]["reason"] = "validation_and_test_logits_are_required"
        _write_json(output / "evaluation_report.json", report)
        return 2

    validation_logits, validation_labels = _load_predictions(
        args.validation_predictions, audit["splits"]["val"]["rows"],
    )
    test_logits, test_labels = _load_predictions(
        args.test_predictions, audit["splits"]["test"]["rows"],
    )
    temperature = fit_temperature(validation_logits, validation_labels)
    before = calibration_metrics(validation_logits, validation_labels)
    after = calibration_metrics(validation_logits, validation_labels, temperature=temperature)
    labels = json.loads(Path(args.preprocessing).read_text(encoding="utf-8"))["class_labels"]
    calibration_payload = finalize_artifact({
        "schema_version": 1,
        "artifact_type": "temperature_scaling",
        "artifact_version": "calibration-v1",
        "model_sha256": report["model_sha256"],
        "preprocessing_sha256": report["preprocessing_sha256"],
        "preprocessing_version": "imagenet-224-v1",
        "class_labels": labels,
        "temperature": temperature,
        "fit_split": "validation",
        "leakage_check_passed": True,
        "validation_manifest_sha256": audit["splits"]["val"]["manifest_sha256"],
        "validation_count": len(validation_labels),
        "validation_metrics": {
            "ece_before": before["ece"], "ece_after": after["ece"],
            "brier_before": before["brier"], "brier_after": after["brier"],
        },
    })
    _write_json(output / "calibration-v1.json", calibration_payload)
    test_before = calibration_metrics(test_logits, test_labels)
    test_after = calibration_metrics(test_logits, test_labels, temperature=temperature)
    classification = evaluate_classification(test_logits, test_labels, temperature=temperature)
    probs = np.exp(test_logits / temperature - (test_logits / temperature).max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    report["calibration"] = {
        "status": "EVALUATED", "artifact_sha256": calibration_payload["artifact_sha256"],
        "validation_before": before, "validation_after": after,
        "held_out_test_before": test_before, "held_out_test_after": test_after,
        "held_out_classification": classification,
        "selective_risk": selective_risk(probs, test_labels),
    }
    _save_reliability_diagram(
        validation_logits, validation_labels, temperature,
        output / "reliability-diagram-validation.png",
    )
    _save_reliability_diagram(
        test_logits, test_labels, temperature,
        output / "reliability-diagram-held-out-test.png",
    )
    if args.ood_validation_scores and args.ood_manifest:
        ood = np.load(args.ood_validation_scores, allow_pickle=False)
        benchmark = evaluate_ood(ood["in_distribution_scores"], ood["ood_scores"])
        ood_payload = finalize_artifact({
            "schema_version": 1, "artifact_type": "ood_threshold",
            "artifact_version": "ood-threshold-v1",
            "model_sha256": report["model_sha256"],
            "calibration_artifact_sha256": calibration_payload["artifact_sha256"],
            "preprocessing_sha256": report["preprocessing_sha256"],
            "method": "msp", "threshold": benchmark["threshold_at_tpr95"],
            "threshold_split": "ood_validation", "external_ood_validated": True,
            "in_distribution_manifest_sha256": audit["splits"]["val"]["manifest_sha256"],
            "ood_manifest_sha256": file_sha256(args.ood_manifest),
            "in_distribution_count": len(ood["in_distribution_scores"]),
            "ood_count": len(ood["ood_scores"]),
            "benchmark": benchmark,
        })
        _write_json(output / "ood-threshold-v1.json", ood_payload)
        report["ood"] = {
            "status": "EVALUATED", "artifact_sha256": ood_payload["artifact_sha256"],
            **benchmark,
        }
    else:
        report["ood"]["reason"] = "external_ood_validation_scores_and_manifest_are_required"
    _write_json(output / "evaluation_report.json", report)
    return 0


def _save_reliability_diagram(logits: np.ndarray, labels: np.ndarray, temperature: float,
                              path: Path) -> None:
    import matplotlib.pyplot as plt

    scaled = logits / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, 16)
    expected: list[float] = []
    observed: list[float] = []
    for lower, upper in pairwise(edges):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            expected.append(float(confidence[mask].mean()))
            observed.append(float(correct[mask].mean()))
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.plot(expected, observed, marker="o")
    axis.set(xlabel="Calibrated confidence", ylabel="Empirical accuracy", title="Reliability diagram")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
