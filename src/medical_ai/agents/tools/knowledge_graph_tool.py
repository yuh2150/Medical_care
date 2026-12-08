from medical_ai.agents.domain.models import CitationReference, ToolResult
from medical_ai.knowledge_graph.application.path_validation import complete_path_context
from medical_ai.rag.application.agentic_retrieval import grade_candidates, plan_queries
from medical_ai.rag.domain.models import RetrievalFilters


class KnowledgeGraphTool:
    name = "knowledge_graph_lookup"
    allowed_roles = frozenset({"clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"kg:read", "rag:read"})
    risk_level, idempotent = "low", True

    def __init__(self, retriever):
        if retriever.scope.lane != "serving":
            raise PermissionError("Agent cannot access draft research graph")
        self.retriever = retriever

    def execute(self, request):
        import asyncio

        documents = (request.document_id,) if request.document_id else tuple(request.rag_document_ids or ()) or None
        if request.document_id and request.rag_document_ids and request.document_id not in request.rag_document_ids:
            return ToolResult(tool_name=self.name, status="rejected", error_code="invalid_request")
        filters = RetrievalFilters(
            tenant_id=request.tenant_id,
            principal_ids=(request.user_id,) if request.user_id else (),
            roles=tuple(sorted(request.roles)),
            document_ids=documents,
        )
        plan = plan_queries(request.message)
        if plan.decision != "retrieve":
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                error_code="insufficient_evidence",
                data={"decision": plan.decision, "reason": plan.reason},
            )
        attempts = []
        outcome = {"decision": "insufficient_evidence"}

        async def collect():
            selected = {}
            for question in plan.queries:
                if hasattr(self.retriever, "search_with_trace"):
                    found, trace = await self.retriever.search_with_trace(query=question, filters=filters, limit=10)
                    outcome.update(trace)
                else:
                    found = await self.retriever.search(query=question, filters=filters, limit=10)
                    trace = {}
                attempts.append({"query": question, "candidates": len(found), "trace": trace})
                if outcome["decision"] in {"conflicting_evidence", "refuse"}:
                    return []
                selected.update({value.chunk_id: value for value in found})
                if grade_candidates(request.message, list(selected.values()))["status"] == "candidates_found":
                    break
            return complete_path_context(list(selected.values())[:10])

        try:
            values = asyncio.run(asyncio.wait_for(collect(), timeout=min(10, request.tool_timeout_seconds)))
        except TimeoutError:
            outcome["decision"] = "timeout"
            values = []
        except Exception as exc:  # noqa: BLE001 - bounded optional dependency; no raw error/credentials in output
            outcome.update(decision="dependency_error", error_type=type(exc).__name__)
            values = []
        if not values:
            blocked = outcome["decision"] in {"conflicting_evidence", "refuse"}
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                error_code=outcome["decision"]
                if outcome["decision"] in {"timeout", "dependency_error"}
                else "insufficient_evidence",
                data={
                    "decision": "refuse" if blocked else "dense_fallback_or_abstain",
                    "reason": outcome["decision"],
                    "requires_review": outcome["decision"] == "conflicting_evidence",
                    "clinical_support": "NOT_ESTABLISHED",
                    "retrieval_attempts": attempts,
                },
            )
        grade = grade_candidates(request.message, values)
        if grade["status"] != "candidates_found":
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                error_code="insufficient_evidence",
                data={"decision": "clarify_or_abstain", "grade": grade, "clinical_support": "NOT_ESTABLISHED"},
            )
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "evidence_found": True,
                "grade": grade,
                "generation_executed": False,
                "retrieval_attempts": attempts,
                "clinical_support": "NOT_ESTABLISHED",
            },
            citations=[
                CitationReference(
                    document_id=c.document_id,
                    chunk_id=c.chunk_id,
                    source_uri=c.source_uri or "",
                    source_name=c.title or c.document_id,
                    score=1 / (i + 1),
                )
                for i, c in enumerate(values)
            ],
        )
