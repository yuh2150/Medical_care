from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, CitationReference, ToolResult
from medical_ai.rag.application.medical_query import MedicalQueryProcessor
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.domain.models import RetrievalFilters


class RagTool:
    name = "rag"
    allowed_roles = frozenset({"clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"rag:read"})
    risk_level = "low"
    idempotent = True

    def __init__(self, service: CanonicalRagService) -> None:
        self._service = service

    def execute(self, request: AgentRequest) -> ToolResult:
        document_ids = tuple(request.rag_document_ids) if request.rag_document_ids else None
        if request.document_id:
            if document_ids and request.document_id not in document_ids:
                return ToolResult(tool_name=self.name, status="rejected", error_code="invalid_request")
            document_ids = (request.document_id,)
        variants = (
            MedicalQueryProcessor().retrieval_variants(request.message)
            if request.max_retrieval_attempts > 1
            else [request.message]
        )
        attempts = 0
        for query in variants[: request.max_retrieval_attempts]:
            attempts += 1
            filters = (
                {"retrieval_filters": RetrievalFilters(tenant_id=request.tenant_id, document_ids=document_ids)}
                if document_ids
                else {}
            )
            result = self._service.answer(
                tenant_id=request.tenant_id,
                question=query,
                principal_ids=(request.user_id,) if request.user_id else (),
                roles=tuple(sorted(request.roles)),
                **filters,
            )
            if (
                not result.insufficient_evidence
                or result.provenance.get("outbound_provider_policy")
                or hasattr(getattr(self._service, "_retriever", None), "search_with_trace")
            ):
                break
        if result.insufficient_evidence or result.provenance.get("citation_evidence_valid") is not True:
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                error_code="insufficient_evidence",
                data={"retrieval_attempts": attempts},
            )
        citations = [
            CitationReference(
                document_id=item.document_id,
                chunk_id=item.chunk_id,
                source_uri=item.source_uri,
                source_name=item.source_name,
                score=item.score,
            )
            for item in result.citations
        ]
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "answer": result.answer,
                "insufficient_evidence": False,
                "citation_evidence_valid": True,
                "retrieval_attempts": attempts,
                "claim_evidence_statuses": [
                    item.get("evidence_status") for item in result.provenance.get("claims", [])
                ],
            },
            citations=citations,
        )
