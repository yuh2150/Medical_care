from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from medical_ai.rag.application.services import CanonicalRagService


@dataclass(frozen=True, slots=True)
class RetrievalEvaluationCase:
    tenant_id: str
    question: str
    relevant_chunk_ids: set[str]


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant_ids) / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for position, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / position
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, item in enumerate(retrieved_ids[:k], start=1)
        if item in relevant_ids
    )
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(k, len(relevant_ids)) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_retrieval(
    service: CanonicalRagService, cases: list[RetrievalEvaluationCase], *, k: int = 5
) -> dict[str, float]:
    scores = []
    for case in cases:
        result = service.answer(tenant_id=case.tenant_id, question=case.question, top_k=k)
        ids = [context.chunk.chunk_id for context in result.contexts]
        scores.append(
            (
                recall_at_k(ids, case.relevant_chunk_ids, k),
                reciprocal_rank(ids, case.relevant_chunk_ids),
                ndcg_at_k(ids, case.relevant_chunk_ids, k),
            )
        )
    if not scores:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    return {
        "recall_at_k": sum(score[0] for score in scores) / len(scores),
        "mrr": sum(score[1] for score in scores) / len(scores),
        "ndcg_at_k": sum(score[2] for score in scores) / len(scores),
    }


def evaluate_answer_quality(
    *,
    question: str,
    answer: str,
    contexts: list[str],
    governed_contexts=None,
    tenant_id: str | None = None,
    provider_policy=None,
    judge=None,
) -> dict[str, Any]:
    """Evaluation judges have the same outbound boundary as generation.

    No SDK may silently select its default external provider. A configured judge
    must identify its provider and receive only the exact governed evidence.
    Clinical correctness still requires independently reviewed reference labels.
    """
    if provider_policy is None or not tenant_id or not governed_contexts:
        raise PermissionError("Evaluation requires governed evidence and an explicit provider policy")
    if contexts != [item.chunk.text for item in governed_contexts]:
        raise PermissionError("Evaluation evidence differs from governed context")
    allowed, reason = provider_policy.authorize(
        governed_contexts, question=question + "\n" + answer, tenant_id=tenant_id, purpose="medical_evaluation"
    )
    if not allowed:
        raise PermissionError(f"Evaluation provider denied: {reason}")
    if judge is None or getattr(judge, "provider", None) != provider_policy.provider:
        raise PermissionError("Evaluation judge provider is not bound to the approved policy")
    return judge.evaluate(question=question, answer=answer, contexts=contexts)
