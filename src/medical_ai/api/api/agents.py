from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request

from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.graph.unified_graph import UnifiedState, build_unified_supervisor_graph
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
    UnifiedAgentResponse,
)

router = APIRouter(prefix="/v1/agents", tags=["agents"])


@router.post("/skin-analysis", response_model=AgentRunResponse)
async def analyze_skin_uploads(request: Request, principal: Principal = Depends(auth_guard)):
    """Upload 1–5 images to the existing LangGraph. Never accept a client filesystem/object URI."""
    from hashlib import sha256

    from starlette.concurrency import run_in_threadpool
    from starlette.datastructures import UploadFile as StarletteUploadFile

    from medical_ai.api.dependencies.uploads import validated_skin_image

    require_scope(principal, "ml:infer")
    require_scope(principal, "rag:read")
    require_role(principal, {"clinician", "admin", "service"})
    async with request.form(max_files=5, max_fields=5) as form:
        files = form.getlist("files")
        if not files or len(files) > 5 or any(not isinstance(f, StarletteUploadFile) for f in files):
            raise HTTPException(422, "Provide 1–5 image files")
        try:
            top_k = int(str(form.get("top_k", "3")))
        except ValueError as exc:
            raise HTTPException(422, "Invalid top_k") from exc
        if not 1 <= top_k <= 22:
            raise HTTPException(422, "top_k must be 1–22")
        message = str(form.get("message", "Skin image research analysis and medical evidence"))
        if not 1 <= len(message) <= 4000:
            raise HTTPException(422, "Invalid message")
        from pydantic import ValidationError

        from medical_ai.agents.domain.skin_context import SkinContext

        try:
            raw_context = str(form.get("skin_context", ""))
            if len(raw_context) > 20000:
                raise ValueError("Context too large")
            context = SkinContext.model_validate_json(raw_context) if raw_context else None
            xai_method = str(form.get("xai_method", "gradcam"))
            if xai_method not in {"none", "gradcam", "gradcam++"}:
                raise ValueError("Unsupported XAI method")
            payload = AgentRunRequest(
                message=message,
                tenant_id=principal.tenant_id,
                conversation_id=str(form.get("conversation_id") or uuid4().hex),
                top_k=top_k,
                skin_context=context,
                xai_method=xai_method,
            )
        except (ValidationError, ValueError) as exc:
            raise HTTPException(422, "Invalid optional clinical context or XAI method") from exc
        # Validate every upload before writing objects or invoking a model.
        validated = [await validated_skin_image(f) for f in files]
        store = request.app.state.container.object_store
        namespace = sha256(principal.tenant_id.encode()).hexdigest()
        uris = []
        try:
            for content, mime, suffix in validated:
                key = f"agent-skin/{namespace}/{uuid4().hex}/image{suffix}"
                uri = await run_in_threadpool(store.put_bytes, content, key, content_type=mime)
                uris.append(uri)
            payload = payload.model_copy(update={"image_paths": uris})
            return await run_in_threadpool(_run, request, payload, principal)
        finally:
            # Only derived Grad-CAM artifacts use the audited retention mechanism.
            for uri in uris:
                await run_in_threadpool(store.delete, uri)
            for file in files:
                await file.close()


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
            image_uris=payload.image_paths,
            top_k=payload.top_k,
            skin_context=payload.skin_context,
            xai_method=payload.xai_method,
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
        conversation_id=payload.conversation_id,
        skin_analysis=getattr(result, "skin_analysis", None),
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
        tenant_id=principal.tenant_id, subject_id=principal.subject, conversation_id=conversation_id
    )


@router.post("/run", response_model=AgentRunResponse)
def run_agent(request: Request, payload: AgentRunRequest, principal: Principal = Depends(auth_guard)):
    """Execute tools using the caller's verified roles and scopes."""
    if payload.purpose == "appointment_booking":
        require_scope(principal, "appointments:read")
    elif payload.patient_id:
        require_scope(principal, "patient:read")
    else:
        require_scope(principal, "rag:read")
    if payload.image_path or payload.image_paths:
        raise HTTPException(status_code=403, detail="Image inference is not available on this endpoint")
    public_principal = Principal(
        principal.subject,
        principal.tenant_id,
        principal.roles,
        principal.scopes.intersection(
            {
                "rag:read",
                "kg:read",
                "claims:verify",
                "documents:read",
                "patient:read",
                "patient:read:any",
                "appointments:read",
            }
        ),
        credential_type=principal.credential_type,
    )
    return _run(request, payload, public_principal)


@router.post("/run/internal", response_model=AgentRunResponse)
def run_internal_agent(request: Request, payload: AgentRunRequest, principal: Principal = Depends(internal_auth_guard)):
    """Trusted services may use the image inference tool; FHIR is deliberately absent."""
    return _run(request, payload, principal)


@router.post("/unified", response_model=UnifiedAgentResponse)
def run_unified_agent(request: Request, payload: AgentRunRequest, principal: Principal = Depends(auth_guard)):
    """Unified LangGraph supervisor across Healthcare Analysis, Consultation Support, and Care Management."""
    require_scope(principal, "rag:read")
    if payload.tenant_id != principal.tenant_id:
        raise HTTPException(status_code=403, detail="Tenant access denied")
    if payload.user_id and payload.user_id != principal.subject:
        raise HTTPException(status_code=403, detail="User identity mismatch")
    if payload.image_path or payload.image_paths:
        raise HTTPException(status_code=403, detail="Image inference requires multipart /v1/agents/skin-analysis")

    req_id = payload.request_id or str(uuid4())
    agent_request = AgentRequest(
        message=payload.message,
        tenant_id=payload.tenant_id,
        user_id=principal.subject,
        top_k=payload.top_k,
        skin_context=payload.skin_context,
        xai_method=payload.xai_method,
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
        request_id=req_id,
        roles=set(principal.roles),
        scopes=set(principal.scopes).intersection(
            {
                "rag:read",
                "kg:read",
                "claims:verify",
                "documents:read",
                "patient:read",
                "patient:read:any",
                "appointments:read",
            }
        ),
    )
    graph = build_unified_supervisor_graph(run_agent=request.app.state.container.agent_runner)
    final_state = graph.invoke(UnifiedState(request=agent_request))
    return UnifiedAgentResponse(
        conversation_id=payload.conversation_id,
        lane=final_state["lane"],
        specialists_used=final_state.get("specialists_used", []),
        answer=final_state.get("answer", ""),
        citations=final_state.get("citations", []),
        skin_analysis=final_state.get("skin_analysis"),
        requires_confirmation=final_state.get("requires_confirmation", False),
        confirmation_id=final_state.get("confirmation_id"),
        requires_clinician_review=final_state.get("requires_clinician_review", False),
        escalated=final_state.get("escalated", False),
        escalation_reason=final_state.get("escalation_reason"),
        status=final_state.get("status", "completed"),
        request_id=req_id,
        execution_trace=final_state.get("execution_trace", []),
        total_latency_ms=final_state.get("total_latency_ms", 0.0),
        abstention_reasons=final_state.get("abstention_reasons", []),
        structured_data=final_state.get("structured_data", {}),
    )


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
            review_id=review_id,
            tenant_id=payload.tenant_id,
            actor_id=principal.subject,
            roles=set(principal.roles),
            scopes=set(principal.scopes),
            resume_token=payload.resume_token,
            expected_revision=payload.expected_revision,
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
            review_id=review_id,
            tenant_id=payload.tenant_id,
            actor_id=principal.subject,
            roles=set(principal.roles),
            scopes=set(principal.scopes),
            expected_revision=payload.expected_revision,
            reason_code=payload.reason_code,
        )
        return _review_response(record)
    except (ReviewNotFound, ReviewAuthorizationDenied, ReviewConflict) as exc:
        raise _review_error(exc) from exc
