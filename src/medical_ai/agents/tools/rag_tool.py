from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, CitationReference, ToolResult
from medical_ai.rag.application.services import CanonicalRagService


class RagTool:
    name = "rag"
    allowed_roles = frozenset({"clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"rag:read"})
    risk_level = "low"
    idempotent = True

    def __init__(self, service: CanonicalRagService) -> None:
        self._service = service

    def execute(self, request: AgentRequest) -> ToolResult:
        result = self._service.answer(tenant_id=request.tenant_id, question=request.message,
                                      principal_ids=(request.user_id,) if request.user_id else (),
                                      roles=tuple(sorted(request.roles)))
        if result.insufficient_evidence or result.provenance.get("citation_evidence_valid") is not True:
            return ToolResult(tool_name=self.name, status="rejected", error_code="insufficient_evidence")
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
                "claim_evidence_statuses": [
                    item.get("evidence_status") for item in result.provenance.get("claims", [])
                ],
            },
            citations=citations,
        )
