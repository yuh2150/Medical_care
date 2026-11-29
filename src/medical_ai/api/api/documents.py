from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from medical_ai.api.dependencies.auth import (
    Principal,
    auth_guard,
    require_role,
    require_scope,
    require_tenant,
)
from medical_ai.api.dependencies.uploads import validated_medical_document
from medical_ai.api.schemas.documents import (
    DocumentAnalysisResponse,
    DocumentClaimsRequest,
    DocumentClaimsResponse,
    DocumentQuestionRequest,
    DocumentQuestionResponse,
)
from medical_ai.documents.application.service import DocumentAnalysisError
from medical_ai.platform.audit import log_audit_event

router = APIRouter(prefix="/v1/medical/documents", tags=["medical-documents"])


def _service(request: Request):
    service = getattr(request.app.state.container, "document_analysis_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Document analysis is not configured")
    return service


def _authorize(principal: Principal, tenant_id: str, *, write: bool) -> None:
    require_tenant(principal, tenant_id)
    require_role(principal, {"clinician", "admin", "service"})
    require_scope(principal, "documents:analyze" if write else "documents:read")


def _response(analysis) -> DocumentAnalysisResponse:
    return DocumentAnalysisResponse(
        document_id=analysis.document_id,
        document_version=analysis.artifact_revision,
        content_hash=analysis.content_hash,
        document_type=analysis.document_type,
        processing_status=analysis.processing_status,
        page_count=analysis.page_count,
        structured_sections=[{
            "section_id": item.section_id,
            "heading": item.heading,
            "page_start": item.page_start,
            "page_end": item.page_end,
            "text_digest": item.text_digest,
            "excerpt": item.text[:500],
            "source": item.source.model_dump(),
        } for item in analysis.sections],
        extracted_fields=[item.model_dump() for item in analysis.fields],
        tables=[item.model_dump() for item in analysis.tables],
        summary=analysis.summary.model_dump(),
        claim_candidates=[item.model_dump() for item in analysis.claim_candidates],
        requires_review=analysis.requires_review,
        warnings=analysis.warnings,
        provider_used=analysis.provider_used,
    )


def _analysis_error(exc: DocumentAnalysisError) -> HTTPException:
    if exc.code in {"document_unavailable"}:
        return HTTPException(status_code=404, detail="Document analysis not found")
    if exc.code in {"patient_authorization_unavailable", "phi_detected"}:
        return HTTPException(status_code=403, detail="Document class is not permitted")
    return HTTPException(status_code=422, detail="Document could not be analyzed safely")


@router.post("/analyze", response_model=DocumentAnalysisResponse)
async def analyze_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    tenant_id: Annotated[str, Form()] = "default",
    document_class: Annotated[str, Form()] = "synthetic_knowledge",
    principal: Annotated[Principal, Depends(auth_guard)] = None,
):
    _authorize(principal, tenant_id, write=True)
    content, mime, name, page_count = await validated_medical_document(file)
    try:
        analysis = _service(request).analyze(
            tenant_id=tenant_id, source_name=name, content=content, content_type=mime,
            page_count=page_count, document_class=document_class,
            principal_ids=(principal.subject,), roles=tuple(sorted(principal.roles)),
        )
    except DocumentAnalysisError as exc:
        log_audit_event("document_analysis_denied", {
            "tenant_id": tenant_id, "actor_id": principal.subject, "reason_code": exc.code,
        })
        raise _analysis_error(exc) from exc
    log_audit_event("document_analysis_completed", {
        "tenant_id": tenant_id, "actor_id": principal.subject,
        "document_id": analysis.document_id, "status": analysis.processing_status,
        "section_count": len(analysis.sections), "claim_count": len(analysis.claim_candidates),
    })
    return _response(analysis)


@router.get("/{document_id}/analysis", response_model=DocumentAnalysisResponse)
def get_document_analysis(
    request: Request,
    document_id: str,
    tenant_id: str,
    principal: Annotated[Principal, Depends(auth_guard)],
):
    _authorize(principal, tenant_id, write=False)
    analysis = _service(request).get(tenant_id=tenant_id, document_id=document_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Document analysis not found")
    return _response(analysis)


@router.post("/{document_id}/questions", response_model=DocumentQuestionResponse)
def ask_document(
    request: Request,
    document_id: str,
    payload: DocumentQuestionRequest,
    principal: Annotated[Principal, Depends(auth_guard)],
):
    _authorize(principal, payload.tenant_id, write=False)
    try:
        result = _service(request).ask(
            tenant_id=payload.tenant_id, document_id=document_id, question=payload.question,
        )
    except DocumentAnalysisError as exc:
        raise _analysis_error(exc) from exc
    return DocumentQuestionResponse(**result.model_dump())


@router.post("/{document_id}/claims/extract", response_model=DocumentClaimsResponse)
def extract_document_claims(
    request: Request,
    document_id: str,
    payload: DocumentClaimsRequest,
    principal: Annotated[Principal, Depends(auth_guard)],
):
    _authorize(principal, payload.tenant_id, write=False)
    require_scope(principal, "claims:verify")
    analysis = _service(request).get(tenant_id=payload.tenant_id, document_id=document_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Document analysis not found")
    return DocumentClaimsResponse(
        document_id=document_id,
        claims=[item.model_dump() for item in analysis.claim_candidates],
        requires_review=analysis.requires_review,
    )
