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
    dcg = sum(1.0 / math.log2(position + 1) for position, item in enumerate(retrieved_ids[:k], start=1) if item in relevant_ids)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(k, len(relevant_ids)) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_retrieval(service: CanonicalRagService, cases: list[RetrievalEvaluationCase], *, k: int = 5) -> dict[str, float]:
    scores = []
    for case in cases:
        result = service.answer(tenant_id=case.tenant_id, question=case.question, top_k=k)
        ids = [context.chunk.chunk_id for context in result.contexts]
        scores.append((recall_at_k(ids, case.relevant_chunk_ids, k), reciprocal_rank(ids, case.relevant_chunk_ids), ndcg_at_k(ids, case.relevant_chunk_ids, k)))
    if not scores:
        return {"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}
    return {
        "recall_at_k": sum(score[0] for score in scores) / len(scores),
        "mrr": sum(score[1] for score in scores) / len(scores),
        "ndcg_at_k": sum(score[2] for score in scores) / len(scores),
    }


def evaluate_answer_quality(*, question: str, answer: str, contexts: list[str]) -> dict[str, Any]:
    """Run Ragas and DeepEval lazily so serving does not import evaluator SDKs.

    CI can exercise deterministic IR metrics without remote judge credentials. A
    production evaluation job installs the optional ``rag-eval`` dependency group.
    """
    try:
        from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
        from deepeval.test_case import LLMTestCase
        from ragas import EvaluationDataset, SingleTurnSample, evaluate
        from ragas.metrics.collections import AnswerRelevancy as RagasAnswerRelevancy
        from ragas.metrics.collections import Faithfulness as RagasFaithfulness
    except ImportError as exc:  # pragma: no cover - optional evaluation job dependency
        raise RuntimeError("Install the rag-eval dependency group to run Ragas and DeepEval") from exc
    ragas_dataset = EvaluationDataset(samples=[SingleTurnSample(user_input=question, response=answer, retrieved_contexts=contexts)])
    ragas_result = evaluate(ragas_dataset, metrics=[RagasFaithfulness(), RagasAnswerRelevancy()])
    test_case = LLMTestCase(input=question, actual_output=answer, retrieval_context=contexts)
    deepeval_metrics = [FaithfulnessMetric(), AnswerRelevancyMetric()]
    for metric in deepeval_metrics:
        metric.measure(test_case)
    return {
        "ragas": ragas_result.to_pandas().to_dict(orient="records"),
        "deepeval": {metric.__class__.__name__: metric.score for metric in deepeval_metrics},
    }
