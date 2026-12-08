"""Bounded retrieval reflection. Topic coverage is never clinical claim support."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, replace

from medical_ai.rag.application.clinical_safety import MedicalSafetyGate
from medical_ai.rag.application.medical_query import MedicalQueryProcessor, medical_entities
from medical_ai.rag.domain.models import ProcessedQuery, RetrievalCandidate, RetrievalFilters


@dataclass(frozen=True)
class QueryPlan:
    queries: tuple[str, ...]
    decision: str
    reason: str


def plan_queries(question: str, *, max_queries: int = 3) -> QueryPlan:
    if not 1 <= max_queries <= 3:
        raise ValueError("Query budget invalid")
    normalized = MedicalQueryProcessor().process(question).normalized
    if MedicalSafetyGate().question_risk(normalized):
        return QueryPlan((), "refuse", "safety_policy")
    if re.fullmatch(
        r"(?:what about (?:it|that)|tell me more|help me|còn (?:nó|cái đó)|giúp tôi|nói thêm)[?.!\s]*",
        normalized,
        flags=re.IGNORECASE,
    ):
        return QueryPlan((), "clarify", "missing_topic")
    queries = [normalized]
    # Preserve scope/negation for compound questions; never invent independent positive claims.
    has_negation = re.search(r"\b(?:not|no|without|không|chẳng|đừng)\b", normalized, re.IGNORECASE)
    if not has_negation and len({e.canonical for e in medical_entities(normalized)}) >= 2:
        parts = re.split(r"[;?]|\b(?:and|và)\b", normalized, flags=re.IGNORECASE)
        queries += [part.strip() for part in parts if len(part.strip()) >= 4 and medical_entities(part)]
    return QueryPlan(tuple(dict.fromkeys(queries))[:max_queries], "retrieve", "bounded_topic_decomposition")


def grade_candidates(question: str, candidates: list[RetrievalCandidate]) -> dict:
    required = {entity.canonical for entity in medical_entities(question)}
    observed = {
        entity.canonical for item in candidates[:5] for entity in medical_entities(f"{item.title or ''} {item.content}")
    }
    matched = required & observed
    coverage = len(matched) / len(required) if required else None
    return {
        "status": "empty" if not candidates else ("partial_topic" if required - matched else "candidates_found"),
        "topic_coverage": coverage,
        "candidate_count": len(candidates),
        "clinical_support": "NOT_ASSESSED",
        "approval": "NOT_ASSESSED",
    }


class AdaptiveEvidenceRetriever:
    def __init__(self, retriever, *, max_attempts: int = 3, timeout_seconds: float = 30):
        if not 1 <= max_attempts <= 3 or not 0.1 <= timeout_seconds <= 60:
            raise ValueError("Adaptive retrieval bounds invalid")
        self.retriever, self.max_attempts, self.timeout_seconds = retriever, max_attempts, timeout_seconds

    async def search_with_trace(self, *, query: ProcessedQuery, filters: RetrievalFilters):
        plan = plan_queries(query.normalized, max_queries=self.max_attempts)
        trace = {"decision": plan.decision, "reason": plan.reason, "attempts": [], "clinical_support": "NOT_ASSESSED"}
        if plan.decision != "retrieve":
            return [], trace

        async def execute():
            candidates, seen = [], set()
            pending = [query, *[MedicalQueryProcessor().process(part) for part in plan.queries[1:]]]
            # Retry a missing-evidence expanded search with the exact original question.
            if query.dense_query != query.normalized:
                pending.append(ProcessedQuery(query.original, query.normalized, query.normalized, query.normalized))
            for attempt, variant in enumerate(pending[: self.max_attempts], 1):
                if (variant.dense_query, variant.lexical_query) in seen:
                    continue
                seen.add((variant.dense_query, variant.lexical_query))
                found = await self.retriever.search(query=variant, filters=filters)
                # Adapters are not trusted to preserve tenant/document/metadata scope.
                found = [
                    item
                    for item in found
                    if item.tenant_id == filters.tenant_id
                    and (not filters.document_ids or item.document_id in filters.document_ids)
                    and (not filters.languages or item.metadata.get("language") in filters.languages)
                    and (not filters.specialties or item.metadata.get("specialty") in filters.specialties)
                    and (not filters.publishers or item.metadata.get("publisher") in filters.publishers)
                ]
                known = {item.chunk_id: item for item in candidates}
                for item in found:
                    old = known.get(item.chunk_id)
                    if old and (old.document_id, old.content) != (item.document_id, item.content):
                        continue
                    if old is None:
                        known[item.chunk_id] = item
                candidates = list(known.values())[:100]
                grade = grade_candidates(query.normalized, candidates)
                trace["attempts"].append({"number": attempt, "grade": grade, "rewrite_used": variant.rewrite_used})
                if grade["status"] == "candidates_found":
                    break
            trace["decision"] = "candidate_review" if candidates else "abstain"
            return [replace(item, final_rank=i) for i, item in enumerate(candidates, 1)], trace

        try:
            return await asyncio.wait_for(execute(), timeout=self.timeout_seconds)
        except TimeoutError:
            trace["decision"], trace["reason"] = "abstain", "retrieval_timeout"
            return [], trace

    async def search(self, *, query, filters):
        candidates, _trace = await self.search_with_trace(query=query, filters=filters)
        return candidates
