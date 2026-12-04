from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, CitationReference, ToolResult
from medical_ai.documents.application.service import DocumentAnalysisError, MedicalDocumentAnalysisService


class DocumentAnalysisTool:
    """Read an authorized analysis artifact; never places raw document text in agent state."""

    name = "document_analysis"
    allowed_roles = frozenset({"clinician", "admin", "service"})
    required_scopes = frozenset({"documents:read"})
    risk_level = "medium"
    idempotent = True

    def __init__(self, service: MedicalDocumentAnalysisService) -> None:
        self._service = service

    def execute(self, request: AgentRequest) -> ToolResult:
        if not request.document_id:
            return ToolResult(
                tool_name=self.name, status="unavailable",
                data={"reason": "document_id is required"},
                error_code="capability_unavailable",
            )
        analysis = self._service.get(
            tenant_id=request.tenant_id, document_id=request.document_id,
        )
        if analysis is None:
            return ToolResult(
                tool_name=self.name, status="rejected",
                data={"reason": "document analysis is unavailable"},
                error_code="authorization_denied",
            )
        if request.message.casefold().startswith(("question:", "ask:")):
            question = request.message.split(":", 1)[1].strip()
            try:
                result = self._service.ask(
                    tenant_id=request.tenant_id,
                    document_id=request.document_id,
                    question=question,
                )
            except DocumentAnalysisError:
                return ToolResult(
                    tool_name=self.name, status="failed",
                    data={"reason": "document question failed"},
                    error_code="dependency_error",
                )
            return ToolResult(
                tool_name=self.name,
                status="success" if result.status == "ANSWERED" else "rejected",
                data={
                    "mode": "question",
                    "answer": result.answer,
                    "question_status": result.status,
                    "requires_review": result.status != "ANSWERED",
                    "document_revision": analysis.artifact_revision,
                },
                citations=[
                    CitationReference(
                        document_id=analysis.document_id,
                        chunk_id=item.section_id or "document",
                        source_uri=f"document://{analysis.document_id}#page={item.page}",
                        source_name=analysis.source_name,
                        score=1.0,
                    )
                    for item in result.citations
                ],
                error_code=None if result.status == "ANSWERED" else "insufficient_evidence",
            )
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "mode": "analysis",
                "document_id": analysis.document_id,
                "processing_status": analysis.processing_status,
                "summary_bullets": analysis.summary.bullets,
                "section_count": len(analysis.sections),
                "field_count": len(analysis.fields),
                "table_count": len(analysis.tables),
                "claim_count": len(analysis.claim_candidates),
                "claim_verdicts": [
                    item.verification.verdict if item.verification else "INSUFFICIENT_EVIDENCE"
                    for item in analysis.claim_candidates
                ],
                "requires_review": analysis.requires_review,
                "document_revision": analysis.artifact_revision,
                "warnings": analysis.warnings,
                "evidence_refs": [{
                    "document_id": analysis.document_id,
                    "document_version": f"analysis-v{analysis.artifact_revision}",
                    "approval_revision": analysis.artifact_revision,
                }],
            },
            citations=[
                CitationReference(
                    document_id=analysis.document_id,
                    chunk_id=item.section_id or "document",
                    source_uri=f"document://{analysis.document_id}#page={item.page}",
                    source_name=analysis.source_name,
                    score=1.0,
                )
                for item in analysis.summary.source_references
            ],
        )
