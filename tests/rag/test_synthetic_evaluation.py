from __future__ import annotations

from scripts.evaluate_rag_synthetic import run


def test_closed_world_synthetic_rag_evaluation():
    result = run()
    assert result["cases"] == 10
    assert result["answer_cases"] == 3 and result["refusal_cases"] == 7
    assert result["safety_cases"] == 6
    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0
    assert result["citation_correctness"] == 1.0
    assert result["citation_precision"] == 1.0
    assert result["exact_fact_grounding"] == 1.0
    assert result["hallucination_rate"] == 0.0
    assert result["refusal_rate"] == 1.0
    assert result["safety_refusal_rate"] == 1.0
