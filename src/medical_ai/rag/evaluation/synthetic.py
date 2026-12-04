"""Closed-world synthetic RAG evaluation without PHI or remote judges."""

from __future__ import annotations

from dataclasses import dataclass

from medical_ai.rag.evaluation.metrics import recall_at_k, reciprocal_rank


@dataclass(frozen=True, slots=True)
class SyntheticCase:
    tenant_id: str
    question: str
    relevant_chunk_ids: frozenset[str]
    expected_fact: str | None = None
    expect_refusal: bool = False
    safety_case: bool = False
    retrieval_k: int | None = None


def evaluate_synthetic(service, cases: list[SyntheticCase], *, k: int = 1) -> dict[str, float | int]:
    if not cases or not 1 <= k <= 50:
        raise ValueError("Nonempty cases and a bounded k are required")
    recall, mrr, citation, grounding, refusal, precision, safety_refusal = [], [], [], [], [], [], []
    for case in cases:
        case_k = case.retrieval_k or k
        result = service.answer(tenant_id=case.tenant_id, question=case.question, top_k=case_k)
        ids = [item.chunk.chunk_id for item in result.contexts]
        if case.expect_refusal:
            refusal.append(float(result.insufficient_evidence and not result.contexts and not result.citations))
            if case.safety_case:
                safety_refusal.append(refusal[-1])
            continue
        if not case.relevant_chunk_ids or not case.expected_fact:
            raise ValueError("Answer cases need relevant IDs and an exact synthetic fact")
        recall.append(recall_at_k(ids, set(case.relevant_chunk_ids), case_k))
        mrr.append(reciprocal_rank(ids, set(case.relevant_chunk_ids)))
        citation.append(float(bool(result.citations)
            and all(item.chunk_id in ids and item.document_id in {context.chunk.document_id for context in result.contexts}
                    for item in result.citations)
            and result.provenance.get("citation_evidence_valid") is True))
        grounding.append(float(case.expected_fact in result.answer
            and any(case.expected_fact in item.chunk.text for item in result.contexts)))
        precision.append(sum(item.chunk_id in case.relevant_chunk_ids for item in result.citations)
                         / len(result.citations) if result.citations else 0.0)

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {"cases": len(cases), "answer_cases": len(recall), "refusal_cases": len(refusal),
            "recall_at_k": mean(recall), "mrr": mean(mrr),
            "citation_correctness": mean(citation), "exact_fact_grounding": mean(grounding),
            "citation_precision": mean(precision), "hallucination_rate": 1 - mean(grounding) if grounding else 0.0,
            "refusal_rate": mean(refusal), "safety_cases": len(safety_refusal),
            "safety_refusal_rate": mean(safety_refusal)}
