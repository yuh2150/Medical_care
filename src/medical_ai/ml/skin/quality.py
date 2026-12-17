"""Versioned release gates; unavailable measurements never count as passing."""

import math

from medical_ai.ml.config.acceptance import load_acceptance


def quality_gate(metrics: dict, calibration: dict, latency: dict) -> dict:
    limits, digest = load_acceptance()
    values = {
        "min_accuracy": metrics.get("accuracy"),
        "min_macro_f1": metrics.get("macro_f1"),
        "min_macro_recall": metrics.get("macro_recall", metrics.get("balanced_accuracy")),
        "min_auc": metrics.get("auc", metrics.get("macro_auroc_ovr")),
        "max_ece": calibration.get("ece"),
        "max_latency_ms": latency.get("p95_ms"),
    }
    checks = []
    for name, value in values.items():
        finite = isinstance(value, (int, float)) and math.isfinite(value)
        passed = bool(finite and (value >= limits[name] if name.startswith("min_") else value <= limits[name]))
        checks.append({"name": name, "value": value, "threshold": limits[name], "passed": passed})
    return {
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "thresholds_sha256": digest,
        "release": "BLOCKED_INDEPENDENT_CLINICAL_AND_OOD_REVIEW_REQUIRED",
    }
