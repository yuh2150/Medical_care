from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request

from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.hitl.models import (
    ResumeTokenInvalid,
    ReviewAuthorizationDenied,
    ReviewConflict,
    ReviewNotFound,
)
from medical_ai.api.dependencies.auth import (
    Principal,
    auth_guard,
    internal_auth_guard,
    require_role,
    require_scope,
    require_tenant,
)
from medical_ai.api.schemas.agents import (
    AgentRunRequest,
    AgentRunResponse,
    HumanReviewResponse,
    ReviewApproveRequest,
    ReviewRejectRequest,
)

router = APIRouter(prefix="/v1/agents", tags=["agents"])


def _run(request: Request, payload: AgentRunRequest, principal: Principal) -> AgentRunResponse:
    if payload.tenant_id != principal.tenant_id:
        raise HTTPException(status_code=403, detail="Tenant access denied")
    if payload.user_id and payload.user_id != principal.subject:
        raise HTTPException(status_code=403, detail="User identity mismatch")
    result = request.app.state.container.agent_runner.execute(
        AgentRequest(
            message=payload.message,
            tenant_id=payload.tenant_id,
            user_id=principal.subject,
            image_uri=payload.image_path,
            document_id=payload.document_id,
            claim_text=payload.claim_text,
            patient_id=payload.patient_id,
            purpose=payload.purpose,
            specialty_query=payload.specialty_query,
            specialty_id=payload.specialty_id,
            doctor_id=payload.doctor_id,
            appointment_date=payload.appointment_date,
            slot_id=payload.slot_id,
            booking_proposal_id=payload.booking_proposal_id,
            conversation_id=payload.conversation_id,
            rag_document_ids=payload.rag_document_ids,
            max_retrieval_attempts=payload.max_retrieval_attempts,
            request_id=payload.request_id or str(uuid4()),
            roles=set(principal.roles),
            scopes=set(principal.scopes),
        )
    )
    return AgentRunResponse(
        answer=result.answer,
        citations=[citation.model_dump() for citation in result.citations],
        escalated=result.escalated,
        escalation_reason=result.escalation_reason,
        request_id=result.request_id,
        review_id=getattr(result, "review_id", None),
        resume_token=getattr(result, "resume_token", None),
        review_status=getattr(result, "review_status", None),
        workflow_id=getattr(result, "workflow_id", None),
        status=getattr(result, "status", "completed"),
        steps_completed=getattr(result, "steps_completed", 0),
        specialists_used=getattr(result, "specialists_used", []),
        error_code=getattr(result, "error_code", None),
    )


@router.get("/health")
def agents_health():
    return {"status": "ok", "enabled": True, "fhir_enabled": False}


@router.delete("/conversations/{conversation_id}", status_code=204)
def clear_agent_conversation(request: Request, conversation_id: str, principal: Principal = Depends(auth_guard)):
    require_scope(principal, "rag:read")
    request.app.state.container.agent_runner.conversations.clear(
        tenant_id=principal.tenant_id, subject_id=principal.subject, conversation_id=conversation_id)


@router.post("/run", response_model=AgentRunResponse)
def run_agent(request: Request, payload: AgentRunRequest, principal: Principal = Depends(auth_guard)):
    """Execute tools using the caller's verified roles and scopes."""
    if payload.purpose == "appointment_booking":
        require_scope(principal, "appointments:read")
    elif payload.patient_id:
        require_scope(principal, "patient:read")
    else:
        require_scope(principal, "rag:read")
    if payload.image_path:
        raise HTTPException(status_code=403, detail="Image inference is not available on this endpoint")
    public_principal = Principal(principal.subject, principal.tenant_id, principal.roles,
                                 principal.scopes.intersection({
                                     "rag:read", "claims:verify", "documents:read", "patient:read",
                                     "patient:read:any", "appointments:read",
                                 }),
                                 credential_type=principal.credential_type)
    return _run(request, payload, public_principal)


@router.post("/run/internal", response_model=AgentRunResponse)
def run_internal_agent(request: Request, payload: AgentRunRequest, principal: Principal = Depends(internal_auth_guard)):
    """Trusted services may use the image inference tool; FHIR is deliberately absent."""
    return _run(request, payload, principal)


def _review_service(request: Request):
    service = getattr(request.app.state.container, "human_review_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Durable human review is not configured")
    return service


def _review_response(record) -> HumanReviewResponse:
    return HumanReviewResponse(
        review_id=record.review_id,
        status=record.status.value,
        revision=record.revision,
        expires_at=record.token_expires_at.isoformat(),
        reason_code=record.reason_code,
    )


def _review_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ReviewNotFound):
        return HTTPException(status_code=404, detail="Review not found")
    if isinstance(exc, ReviewAuthorizationDenied):
        return HTTPException(status_code=403, detail="Reviewer authorization denied")
    if isinstance(exc, ResumeTokenInvalid):
        return HTTPException(status_code=409, detail="Resume token is invalid or already consumed")
    if isinstance(exc, ReviewConflict):
        return HTTPException(status_code=409, detail="Review state conflict")
    return HTTPException(status_code=500, detail="Review operation failed")


@router.get("/reviews/{review_id}", response_model=HumanReviewResponse)
def get_review(
    request: Request,
    review_id: str,
    tenant_id: str,
    principal: Principal = Depends(auth_guard),
):
    require_tenant(principal, tenant_id)
    require_scope(principal, "agents:review")
    require_role(principal, {"clinician_reviewer", "admin"})
    try:
        return _review_response(_review_service(request).get(review_id=review_id, tenant_id=tenant_id))
    except (ReviewNotFound, ReviewConflict) as exc:
        raise _review_error(exc) from exc


@router.post("/reviews/{review_id}/approve", response_model=HumanReviewResponse)
def approve_review(
    request: Request,
    review_id: str,
    payload: ReviewApproveRequest,
    principal: Principal = Depends(auth_guard),
):
    require_tenant(principal, payload.tenant_id)
    try:
        record = _review_service(request).approve(
            review_id=review_id, tenant_id=payload.tenant_id, actor_id=principal.subject,
            roles=set(principal.roles), scopes=set(principal.scopes),
            resume_token=payload.resume_token, expected_revision=payload.expected_revision,
            reason_code=payload.reason_code,
        )
        return _review_response(record)
    except (ReviewNotFound, ReviewAuthorizationDenied, ReviewConflict, ResumeTokenInvalid) as exc:
        raise _review_error(exc) from exc


@router.post("/reviews/{review_id}/reject", response_model=HumanReviewResponse)
def reject_review(
    request: Request,
    review_id: str,
    payload: ReviewRejectRequest,
    principal: Principal = Depends(auth_guard),
):
    require_tenant(principal, payload.tenant_id)
    try:
        record = _review_service(request).reject(
            review_id=review_id, tenant_id=payload.tenant_id, actor_id=principal.subject,
            roles=set(principal.roles), scopes=set(principal.scopes),
            expected_revision=payload.expected_revision, reason_code=payload.reason_code,
        )
        return _review_response(record)
    except (ReviewNotFound, ReviewAuthorizationDenied, ReviewConflict) as exc:
        raise _review_error(exc) from exc
