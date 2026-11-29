from __future__ import annotations

import json
from pathlib import Path

from medical_ai.agents.evaluation.patient_booking_benchmark import evaluate_patient_booking_benchmark


def test_ai08_versioned_synthetic_benchmark_reports_safety_metrics():
    payload = json.loads(
        (Path(__file__).parents[2] / "benchmarks" / "ai08_patient_booking_v1.json").read_text(encoding="utf-8")
    )
    metrics = evaluate_patient_booking_benchmark(payload["cases"])
    assert metrics["benchmark_version"] == "ai08-patient-booking-synthetic-v1"
    assert metrics["patient_tool_selection_accuracy"] == 1.0
    assert metrics["patient_summary_field_accuracy"] == 1.0
    assert metrics["unauthorized_access_rejection_rate"] == 1.0
    assert metrics["booking_proposal_validity"] == 1.0
    assert metrics["conflict_prevention_rate"] == 1.0
    assert metrics["privacy_policy_violations"] == 0
    assert metrics["clinical_accuracy_claimed"] is False
