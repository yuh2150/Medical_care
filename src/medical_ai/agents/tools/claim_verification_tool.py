from __future__ import annotations

from medical_ai.agents.domain.models import (
    AgentRequest,
    CitationReference,
    SpecialistContext,
    ToolResult,
)
from medical_ai.claims.application.verification import ClaimVerificationService


class ClaimVerificationTool:
    name = "claim_verification"
    allowed_roles = frozenset({"clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"claims:verify"})
    risk_level = "medium"
    idempotent = True

    def __init__(self, service: ClaimVerificationService) -> None:
        self._service = service

    def execute(self, request: AgentRequest) -> ToolResult:
        return self._verify(request, request.claim_text or request.message, source_reference="user_claim")

    def execute_with_context(
        self, request: AgentRequest, context: SpecialistContext | None,
    ) -> ToolResult:
        rag_result = next(
            (item for item in reversed(context.prior_results if context else [])
             if item.tool_name == "rag" and item.status == "success"),
            None,
        )
        if request.claim_text:
            return self._verify(request, request.claim_text, source_reference="user_claim")
        if rag_result is not None:
            return self._verify(
                request, str(rag_result.data.get("answer", "")),
                source_reference="rag_answer",
            )
        return self.execute(request)

    def _verify(self, request: AgentRequest, text: str, *, source_reference: str) -> ToolResult:
        result = self._service.verify(
            tenant_id=request.tenant_id,
            text=text,
            principal_ids=(request.user_id,) if request.user_id else (),
            roles=tuple(sorted(request.roles)),
            source_reference=source_reference,
        )
        evidence_by_id = {item.evidence_id: item for item in result.evidence}
        citations: list[CitationReference] = []
        seen: set[str] = set()
        for decision in result.decisions:
            for evidence_id in decision.evidence_ids:
                evidence = evidence_by_id[evidence_id]
                if evidence.chunk_id in seen:
                    continue
                seen.add(evidence.chunk_id)
                citations.append(CitationReference(
                    document_id=evidence.document_id,
                    chunk_id=evidence.chunk_id,
                    source_uri=evidence.source_uri,
                    source_name=evidence.source_name,
                    score=1.0,
                ))
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "verification_status": result.status,
                "requires_review": result.requires_review,
                "decisions": [item.model_dump() for item in result.decisions],
                "evidence_refs": [
                    {
                        "document_id": item.document_id,
                        "document_version": item.document_version,
                        "approval_revision": item.governance_revision,
                    }
                    for item in result.evidence
                ],
                "provenance": result.provenance.model_dump(),
            },
            citations=citations,
        )
