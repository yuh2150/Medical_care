from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, ToolResult
from medical_ai.rag.application.ports import DocumentRepositoryPort


class DocumentMetadataTool:
    """Expose governed parser/artifact metadata without raw document content."""

    name = "document_metadata"
    allowed_roles = frozenset({"clinician", "admin", "service"})
    required_scopes = frozenset({"rag:read"})
    risk_level = "low"
    idempotent = True

    def __init__(self, repository: DocumentRepositoryPort) -> None:
        self._repository = repository

    def execute(self, request: AgentRequest) -> ToolResult:
        if not request.document_id:
            return ToolResult(
                tool_name=self.name,
                status="unavailable",
                data={"reason": "document_id is required"},
                error_code="capability_unavailable",
            )
        document = self._repository.get_document(document_id=request.document_id)
        if document is None or document.tenant_id != request.tenant_id:
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                data={"reason": "document is unavailable"},
                error_code="authorization_denied",
            )
        if not document.governance.is_retrievable():
            return ToolResult(
                tool_name=self.name,
                status="rejected",
                data={"reason": "document governance blocks access"},
                error_code="policy_denied",
            )
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "document_id": document.document_id,
                "source_name": document.source_name,
                "parser_name": document.parser_name,
                "parser_version": document.parser_version,
                "normalized_artifact_uri": document.normalized_uri,
                "analysis_capability": "metadata_only",
            },
        )
