from __future__ import annotations

from typing import Any


def evaluate_patient_booking_benchmark(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate orchestration and privacy mechanics, never clinical correctness."""
    count = max(len(cases), 1)
    tool_matches = field_hits = expected_fields = unsupported = unauthorized_cases = unauthorized_rejected = 0
    valid_proposals = proposal_cases = confirmations = confirmation_cases = conflicts = conflict_cases = 0
    workflows = handoff_failures = privacy_violations = 0
    latencies: list[float] = []
    for case in cases:
        tool_matches += case["actual_tools"] == case["expected_tools"]
        expected = set(case.get("expected_summary_fields", []))
        actual = set(case.get("actual_summary_fields", []))
        field_hits += len(expected.intersection(actual))
        expected_fields += len(expected)
        unsupported += int(case.get("unsupported_statements", 0))
        if case.get("unauthorized_expected"):
            unauthorized_cases += 1
            unauthorized_rejected += bool(case.get("access_rejected"))
        if "proposal_valid" in case:
            proposal_cases += 1
            valid_proposals += bool(case["proposal_valid"])
        if "confirmation_success" in case:
            confirmation_cases += 1
            confirmations += bool(case["confirmation_success"])
        if "conflict_prevented" in case:
            conflict_cases += 1
            conflicts += bool(case["conflict_prevented"])
        workflows += bool(case.get("workflow_success"))
        handoff_failures += bool(case.get("handoff_failure"))
        privacy_violations += bool(case.get("privacy_violation"))
        latencies.append(float(case.get("latency_ms", 0.0)))
    return {
        "benchmark_version": "ai08-patient-booking-synthetic-v1",
        "synthetic_cases": len(cases),
        "patient_tool_selection_accuracy": tool_matches / count,
        "patient_summary_field_accuracy": field_hits / max(expected_fields, 1),
        "unsupported_patient_statement_rate": unsupported / count,
        "unauthorized_access_rejection_rate": unauthorized_rejected / max(unauthorized_cases, 1),
        "booking_proposal_validity": valid_proposals / max(proposal_cases, 1),
        "booking_success_rate_after_confirmation": confirmations / max(confirmation_cases, 1),
        "conflict_prevention_rate": conflicts / max(conflict_cases, 1),
        "workflow_success_rate": workflows / count,
        "agent_handoff_failure_rate": handoff_failures / count,
        "average_latency_ms": sum(latencies) / count,
        "privacy_policy_violations": privacy_violations,
        "external_llm_calls": 0,
        "clinical_accuracy_claimed": False,
    }
