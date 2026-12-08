"""Group-disjoint benchmark validation and measurement summaries."""

from __future__ import annotations

import math
from statistics import mean


def benchmark_cases(spec: dict) -> dict[str, list[dict]]:
    result = {"development": [], "holdout": []}
    source_splits, questions, families = {}, set(), set()
    for family in spec["families"]:
        split = family["split"]
        if split not in result or family["family"] in families or not family["sources"]:
            raise ValueError("Invalid benchmark family or split")
        families.add(family["family"])
        for source in family["sources"]:
            if source in source_splits and source_splits[source] != split:
                raise ValueError("Source/translation family leaks across splits")
            source_splits[source] = split
        for i, question in enumerate(family["queries"], 1):
            normalized = " ".join(question.casefold().split())
            if not normalized or normalized in questions:
                raise ValueError("Duplicate or empty benchmark query")
            questions.add(normalized)
            result[split].append(
                {
                    "case_id": f"{family['family']}-{i}",
                    "family": family["family"],
                    "question": question,
                    "relevant_sources": list(family["sources"]),
                }
            )
    if not all(result.values()):
        raise ValueError("Both development and holdout are required")
    return result


def summarize_runs(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("No observed runs to summarize")
    result = {}
    for mode in sorted({row["mode"] for row in rows}):
        selected = [row for row in rows if row["mode"] == mode]
        latencies = sorted(row["latency_ms"] for row in selected)
        result[mode] = {
            **{
                key: mean(row[key] for row in selected)
                for key in ("recall_at_1", "recall_at_3", "recall_at_k", "mrr", "ndcg_at_k")
            },
            "queries": len(selected),
            "latency_p50_ms": latencies[(len(latencies) - 1) // 2],
            "latency_p95_ms": latencies[max(0, math.ceil(len(latencies) * 0.95) - 1)],
            "total_latency_ms": sum(latencies),
            "embedding_calls": sum(row["cost"]["embedding_calls"] for row in selected),
            "reranker_pairs": sum(row["cost"]["reranker_pairs"] for row in selected),
            "external_paid_api_calls": 0,
            "monetary_cost": None,
            "monetary_cost_reason": "Local hardware/electricity tariff not supplied; no fabricated price",
        }
    return result
