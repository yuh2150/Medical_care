from __future__ import annotations

import json
from pathlib import Path

from medical_ai.documents.evaluation import evaluate_document_benchmark


def test_ai05_versioned_synthetic_benchmark_reports_required_metrics():
    payload = json.loads(
        (Path(__file__).parents[2] / "benchmarks" / "ai05_document_analysis_v1.json").read_text(
            encoding="utf-8"
        )
    )
    metrics = evaluate_document_benchmark(payload["cases"])
    assert metrics["benchmark_version"] == "ai05-synthetic-v1"
    assert metrics["section_f1"] == 1.0
    assert metrics["field_f1"] == 1.0
    assert metrics["table_accuracy"] == 1.0
    assert metrics["citation_correctness"] == 1.0
    assert metrics["missing_field_hallucination_rate"] == 0.0
    assert metrics["provider_cost_usd"] == 0.0
    assert metrics["clinical_accuracy_claimed"] is False
