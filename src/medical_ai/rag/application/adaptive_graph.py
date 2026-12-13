"""Opt-in query routing; graph topic/path coverage never asserts clinical sufficiency."""

import asyncio
import re

from medical_ai.knowledge_graph.application.path_validation import complete_path_context
from medical_ai.rag.application.agentic_retrieval import grade_candidates, plan_queries
from medical_ai.rag.application.graph_retrieval import named_rank_fusion

RELATIONAL = re.compile(
    r"\b(?:symptoms? of|signs? of|risk factors? for|associated with|relationship between|"
    r"contraindicat\w*|treat\w*|causes?|leads? to|triệu chứng|yếu tố nguy cơ|liên quan|"
    r"chống chỉ định|điều trị|gây ra|dẫn đến)\b",
    re.IGNORECASE,
)


class AdaptiveGraphRetriever:
    def __init__(self, *, dense, graph, enabled=False, top_k=30, timeout=10, graph_weight=0.25):
        if not 1 <= top_k <= 100 or not 0.1 <= timeout <= 60 or not 0 <= graph_weight <= 2:
            raise ValueError("Adaptive graph budgets invalid")
        self.dense, self.graph, self.enabled = dense, graph, enabled
        self.top_k, self.timeout, self.graph_weight = top_k, timeout, graph_weight

    async def search_with_trace(self, *, query, filters):
        plan = plan_queries(query.normalized)
        trace = {
            "decision": plan.decision,
            "reason": plan.reason,
            "attempts": [],
            "clinical_support": "NOT_ASSESSED",
            "graph_enabled": self.enabled,
        }
        if plan.decision != "retrieve":
            return [], trace
        dense_fallback = []

        async def execute():
            nonlocal dense_fallback
            dense = await self.dense.search(query=query.dense_query, filters=filters, limit=self.top_k)
            dense = [
                c
                for c in dense
                if c.tenant_id == filters.tenant_id
                and (not filters.document_ids or c.document_id in filters.document_ids)
            ]
            dense = complete_path_context(dense)
            dense_fallback = dense
            trace["dense_candidates"] = len(dense)
            if not self.enabled or not RELATIONAL.search(query.normalized):
                trace.update(decision="dense", reason="graph_disabled" if not self.enabled else "source_finding_query")
                return dense, trace
            selected = {}
            for variant in plan.queries:
                try:
                    found = await asyncio.wait_for(
                        self.graph.search(query=variant, filters=filters, limit=self.top_k, seed_texts=()),
                        timeout=min(3, self.timeout),
                    )
                except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
                    trace["attempts"].append({"query": variant, "error": type(exc).__name__})
                    continue
                found = [
                    c
                    for c in found
                    if c.tenant_id == filters.tenant_id
                    and (not filters.document_ids or c.document_id in filters.document_ids)
                ]
                # Require every evidence hop in the context; do not use dense bridge nodes to
                # turn an unrelated source-finding question into a graph question.
                complete = complete_path_context(found)
                complete = [c for c in complete if c.metadata.get("graph_support_paths")]
                trace["attempts"].append(
                    {"query": variant, "raw_candidates": len(found), "complete_path_candidates": len(complete)}
                )
                selected.update({c.chunk_id: c for c in complete})
                if grade_candidates(query.normalized, list(selected.values()))["status"] == "candidates_found":
                    break
            graph = list(selected.values())
            grade = grade_candidates(query.normalized, graph)
            trace["graph_grade"] = grade
            if grade["status"] != "candidates_found":
                trace.update(decision="dense_fallback", reason="graph_evidence_missing_or_partial")
                return dense, trace
            # Rank evidence paths by query text coverage and length, never by clinical truth/confidence.
            words = set(re.findall(r"\w+", query.normalized.casefold()))

            def path_score(candidate):
                overlap = len(words & set(re.findall(r"\w+", candidate.content.casefold()))) / max(1, len(words))
                length = min(len(path) for path in candidate.metadata["graph_support_paths"])
                return -overlap, length, candidate.chunk_id

            graph.sort(key=path_score)
            fused = named_rank_fusion(
                {"dense": dense, "graph": graph}, weights={"graph": self.graph_weight}, limit=self.top_k
            )
            # Fusion truncation may remove another hop: validate the whole bundle again.
            fused = complete_path_context(fused)
            trace.update(decision="graph_fusion", reason="relational_query_with_complete_paths")
            return fused, trace

        try:
            return await asyncio.wait_for(execute(), timeout=self.timeout)
        except TimeoutError:
            trace.update(decision="dense_fallback" if dense_fallback else "abstain", reason="retrieval_timeout")
            return dense_fallback, trace

    async def search(self, *, query, filters):
        values, _trace = await self.search_with_trace(query=query, filters=filters)
        return values
