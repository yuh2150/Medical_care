from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.api.dependencies.auth import (
    Principal,
    auth_guard,
    require_role,
    require_scope,
    require_tenant,
)
from medical_ai.api.schemas.claims import ClaimVerifyRequest, ClaimVerifyResponse
from medical_ai.platform.audit import log_audit_event
from medical_ai.rag.application.reliability import RagRetrievalUnavailable

router = APIRouter(prefix="/v1/medical/claims", tags=["medical-claims"])


@router.post("/verify", response_model=ClaimVerifyResponse)
def verify_claims(
    request: Request,
    payload: ClaimVerifyRequest,
    principal: Annotated[Principal, Depends(auth_guard)],
):
    require_tenant(principal, payload.tenant_id)
    require_scope(principal, "claims:verify")
    require_role(principal, {"clinical_user", "clinician", "admin", "service"})
    service = getattr(request.app.state.container, "claim_verification_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Claim verification is not configured")
    preflight = ClinicalPolicyEngine().preflight(AgentRequest(message=payload.text))
    if preflight is not None:
        log_audit_event("claim_verification_denied", {
            "tenant_id": principal.tenant_id,
            "actor_id": principal.subject,
            "reason_code": preflight,
        })
        raise HTTPException(status_code=422, detail="Claim verification denied by clinical privacy policy")
    try:
        result = service.verify(
            tenant_id=payload.tenant_id,
            text=payload.text,
            principal_ids=(principal.subject,),
            roles=tuple(sorted(principal.roles)),
            max_claims=payload.max_claims,
            evidence_limit=payload.evidence_limit,
            source_reference="api_request",
        )
    except RagRetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail="Evidence retrieval is unavailable") from exc
    log_audit_event("claim_verification_completed", {
        "tenant_id": principal.tenant_id,
        "actor_id": principal.subject,
        "request_id": result.request_id,
        "status": result.status,
        "verdicts": [item.verdict for item in result.decisions],
        "evidence_count": len(result.evidence),
    })
    return ClaimVerifyResponse(
        request_id=result.request_id,
        status=result.status,
        requires_review=result.requires_review,
        decisions=[item.model_dump() for item in result.decisions],
        evidence=[item.model_dump(exclude={"span_text", "classification", "approval_status", "annotated_verdict"})
                  for item in result.evidence],
        provenance=result.provenance.model_dump(),
    )
