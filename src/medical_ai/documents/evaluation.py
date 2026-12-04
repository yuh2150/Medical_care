from __future__ import annotations

from statistics import mean


def _distance(left: list[str], right: list[str]) -> int:
    prior = list(range(len(right) + 1))
    for row, left_item in enumerate(left, start=1):
        current = [row]
        for column, right_item in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                prior[column] + 1,
                prior[column - 1] + (left_item != right_item),
            ))
        prior = current
    return prior[-1]


def _prf(expected: set[str], predicted: set[str]) -> tuple[float, float, float]:
    if not expected and not predicted:
        return 1.0, 1.0, 1.0
    true_positive = len(expected & predicted)
    precision = true_positive / max(len(predicted), 1)
    recall = true_positive / max(len(expected), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return precision, recall, f1


def evaluate_document_benchmark(cases: list[dict]) -> dict[str, object]:
    """Score a synthetic contract set; values are not independent clinical validation."""
    characters, character_errors = 0, 0
    words, word_errors = 0, 0
    section_scores = []
    field_scores = []
    claim_scores = []
    table_scores = []
    citation_scores = []
    faithfulness_scores = []
    hallucinated_missing = 0
    missing_total = 0
    successes = 0
    failures = 0
    latencies = []
    for case in cases:
        expected = case["expected"]
        predicted = case["predicted"]
        ground_text = expected.get("ocr_text", "")
        output_text = predicted.get("ocr_text", "")
        characters += len(ground_text)
        character_errors += _distance(list(ground_text), list(output_text))
        ground_words = ground_text.split()
        output_words = output_text.split()
        words += len(ground_words)
        word_errors += _distance(ground_words, output_words)
        section_scores.append(_prf(set(expected["sections"]), set(predicted["sections"])))
        field_scores.append(_prf(set(expected["fields"]), set(predicted["fields"])))
        claim_scores.append(_prf(set(expected["claims"]), set(predicted["claims"])))
        table_scores.append(float(expected["tables"] == predicted["tables"]))
        citation_scores.append(float(predicted.get("citations_correct", False)))
        source = predicted.get("source_text", "")
        bullets = predicted.get("summary_bullets", [])
        faithfulness_scores.append(float(all(item in source for item in bullets)))
        missing = set(expected.get("missing_fields", []))
        missing_total += len(missing)
        hallucinated_missing += len(missing & set(predicted["fields"]))
        succeeded = predicted.get("workflow_status") in {"COMPLETED", "REVIEW_REQUIRED"}
        successes += int(succeeded)
        failures += int(not succeeded)
        latencies.append(float(predicted.get("latency_ms", 0)))
    count = max(len(cases), 1)
    return {
        "benchmark_version": "ai05-synthetic-v1",
        "ocr_cer": character_errors / max(characters, 1),
        "ocr_wer": word_errors / max(words, 1),
        "section_precision": mean(item[0] for item in section_scores),
        "section_recall": mean(item[1] for item in section_scores),
        "section_f1": mean(item[2] for item in section_scores),
        "field_precision": mean(item[0] for item in field_scores),
        "field_recall": mean(item[1] for item in field_scores),
        "field_f1": mean(item[2] for item in field_scores),
        "table_accuracy": mean(table_scores),
        "citation_correctness": mean(citation_scores),
        "summary_extractive_faithfulness": mean(faithfulness_scores),
        "claim_precision": mean(item[0] for item in claim_scores),
        "claim_recall": mean(item[1] for item in claim_scores),
        "missing_field_hallucination_rate": hallucinated_missing / max(missing_total, 1),
        "workflow_success_rate": successes / count,
        "average_latency_ms": mean(latencies),
        "processing_failures": failures,
        "provider_cost_usd": 0.0,
        "clinical_accuracy_claimed": False,
    }
