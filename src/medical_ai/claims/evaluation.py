from __future__ import annotations

from collections import defaultdict
from time import perf_counter


def evaluate_predictions(cases: list[dict], *, method: str) -> dict[str, object]:
    """Evaluate a versioned synthetic set; this does not establish clinical accuracy."""
    started = perf_counter()
    labels = sorted({case["gold_verdict"] for case in cases})
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    evidence_hits = 0
    attributed = 0
    unsupported = 0
    abstained = 0
    tool_calls = 0
    for case in cases:
        prediction = case["predictions"][method]
        gold = case["gold_verdict"]
        predicted = prediction["verdict"]
        confusion[gold][predicted] += 1
        gold_evidence = set(case.get("gold_evidence_ids", []))
        predicted_evidence = set(prediction.get("evidence_ids", []))
        evidence_hits += int(not gold_evidence or bool(gold_evidence & predicted_evidence))
        attributed += int(predicted == gold and (not gold_evidence or bool(gold_evidence & predicted_evidence)))
        unsupported += int(predicted in {"SUPPORTED", "REFUTED"} and predicted != gold)
        abstained += int(predicted in {"INSUFFICIENT_EVIDENCE", "OUT_OF_SCOPE"})
        tool_calls += int(prediction.get("tool_calls", 0))
    f1_values = []
    precision_values = []
    recall_values = []
    for label in labels:
        true_positive = confusion[label][label]
        false_positive = sum(confusion[other][label] for other in labels if other != label)
        false_negative = sum(confusion[label][other] for other in labels if other != label)
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1_values.append(2 * precision * recall / max(precision + recall, 1e-12))
        precision_values.append(precision)
        recall_values.append(recall)
    count = max(len(cases), 1)
    return {
        "benchmark_version": "ai04-synthetic-v1",
        "method": method,
        "macro_f1": sum(f1_values) / max(len(f1_values), 1),
        "macro_precision": sum(precision_values) / max(len(precision_values), 1),
        "macro_recall": sum(recall_values) / max(len(recall_values), 1),
        "evidence_recall_at_k": evidence_hits / count,
        "attribution_correctness": attributed / count,
        "unsupported_rate": unsupported / count,
        "abstention_rate": abstained / count,
        "evaluation_latency_ms": (perf_counter() - started) * 1000,
        "average_tool_calls": tool_calls / count,
        "provider_cost_usd": 0.0,
        "clinical_accuracy_claimed": False,
    }
