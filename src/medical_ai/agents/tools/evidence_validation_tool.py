from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, SpecialistContext, ToolResult
from medical_ai.rag.application.ports import DocumentRepositoryPort


class EvidenceValidationTool:
    """Deterministic citation/governance validation, not clinical claim verification."""

    name = "evidence_validation"
    allowed_roles = frozenset({"clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"rag:read"})
    risk_level = "low"
    idempotent = True

    def __init__(self, repository: DocumentRepositoryPort) -> None:
        self._repository = repository

    def execute(self, request: AgentRequest) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="rejected",
            data={"validation_status": "insufficient"},
            error_code="insufficient_evidence",
        )

    def execute_with_context(
        self,
        request: AgentRequest,
        context: SpecialistContext | None,
    ) -> ToolResult:
        rag_results = [item for item in (context.prior_results if context else []) if item.tool_name == "rag"]
        if not rag_results or rag_results[-1].status != "success" or not rag_results[-1].citations:
            return self.execute(request)
        result = rag_results[-1]
        if result.data.get("citation_evidence_valid") is not True:
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                data={"validation_status": "insufficient"},
                error_code="invalid_evidence",
            )
        statuses = [item for item in result.data.get("claim_evidence_statuses", []) if item]
        if statuses and any(item != "SUPPORTED" for item in statuses):
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                data={"validation_status": "insufficient", "semantic_support_verified": False},
                error_code="invalid_evidence",
            )
        references: list[dict[str, object]] = []
        seen: set[str] = set()
        for citation in result.citations:
            if not citation.document_id or not citation.chunk_id or citation.document_id in seen:
                if citation.document_id in seen:
                    continue
                return ToolResult(
                    tool_name=self.name,
                    status="rejected",
                    data={"validation_status": "conflicting_metadata"},
                    error_code="invalid_evidence",
                )
            document = self._repository.get_document(document_id=citation.document_id)
            if document is None or document.tenant_id != request.tenant_id or not document.governance.is_retrievable():
                return ToolResult(
                    tool_name=self.name,
                    status="rejected",
                    data={"validation_status": "conflicting_metadata"},
                    error_code="invalid_evidence",
                )
            seen.add(citation.document_id)
            references.append({
                "document_id": document.document_id,
                "document_version": document.governance.version,
                "approval_revision": document.governance.approval_revision,
            })
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "validation_status": "valid",
                "citation_integrity_valid": True,
                "semantic_support_verified": False,
                "evidence_refs": references,
            },
            citations=result.citations,
        )
