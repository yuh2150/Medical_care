"""Ranking metrics over explicitly supplied relevance labels; never invent labels."""

from __future__ import annotations

import math


def ranking_metrics(document_ids: list[str], relevant_ids: set[str], *, k: int = 5) -> dict:
    if not relevant_ids or not 1 <= k <= 100:
        raise ValueError("Nonempty relevance judgments and bounded k required")
    ranked = list(dict.fromkeys(document_ids))
    hits = [index for index, value in enumerate(ranked, 1) if value in relevant_ids]
    dcg = sum(1 / math.log2(index + 1) for index in hits if index <= k)
    ideal = sum(1 / math.log2(index + 1) for index in range(1, min(k, len(relevant_ids)) + 1))
    return {
        "recall_at_1": len(set(ranked[:1]) & relevant_ids) / len(relevant_ids),
        "recall_at_3": len(set(ranked[:3]) & relevant_ids) / len(relevant_ids),
        "recall_at_k": len(set(ranked[:k]) & relevant_ids) / len(relevant_ids),
        "mrr": 1 / hits[0] if hits else 0.0,
        "ndcg_at_k": dcg / ideal,
    }
