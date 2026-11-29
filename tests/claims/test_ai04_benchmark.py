from __future__ import annotations

import json
from pathlib import Path

from medical_ai.claims.evaluation import evaluate_predictions


def test_versioned_synthetic_benchmark_covers_required_cases_and_metrics():
    path = Path(__file__).parents[2] / "benchmarks" / "ai04_claim_verification_v1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    categories = {case["category"] for case in payload["cases"]}
    assert categories == {
        "true", "false", "negation", "missing_conditions", "conflict", "no_evidence",
        "expired_guideline", "out_of_scope", "multiple_evidence", "prompt_injection",
    }
    reports = {
        method: evaluate_predictions(payload["cases"], method=method)
        for method in ("citation_only", "semantic", "rag_claim")
    }
    assert reports["rag_claim"]["macro_f1"] > reports["citation_only"]["macro_f1"]
    assert reports["rag_claim"]["provider_cost_usd"] == 0.0
    assert reports["rag_claim"]["clinical_accuracy_claimed"] is False
    assert 0 <= reports["rag_claim"]["evidence_recall_at_k"] <= 1
