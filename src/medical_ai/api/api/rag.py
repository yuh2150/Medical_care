from __future__ import annotations

from dataclasses import asdict
from time import perf_counter
from uuid import NAMESPACE_URL, UUID, uuid5

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response

from medical_ai.api.dependencies.auth import (
    Principal,
    auth_guard,
    get_auth_settings,
    internal_auth_guard,
    require_personal_identity,
    require_role,
    require_scope,
    require_tenant,
)
from medical_ai.api.dependencies.uploads import validated_document
from medical_ai.api.schemas.rag import (
    GovernanceResponse,
    GovernanceTransitionRequest,
    RagChatRequest,
    RagChatResponse,
    RagDocumentMutationResponse,
    RagIngestRequest,
    RagIngestResponse,
    RagReindexTenantRequest,
    RagSyncCheckResponse,
    RagUploadResponse,
)
from medical_ai.rag.application.lifecycle import LifecycleActor, RagLifecycle
from medical_ai.rag.application.orphan_inventory import RagOrphanInventory
from medical_ai.rag.application.reliability import RagRetrievalUnavailable
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.domain.models import IngestConflict, RetrievalFilters

router = APIRouter(prefix="/v1/rag", tags=["rag"])


def _managed_context(request, document_id, principal):
    _manager(principal, principal.tenant_id)
    if str(UUID(document_id)) != document_id:
        raise HTTPException(status_code=422, detail="Canonical UUID required")
    return _service(request).managed_documents()


@router.put("/admin/documents/{document_id}/file")
async def admin_stage_document(request: Request, document_id: UUID,
    file: UploadFile = File(...), principal: Principal = Depends(auth_guard)):
    manager = _managed_context(request, str(document_id), principal)
    document_id = uuid5(NAMESPACE_URL, f"medicalcare-managed:{principal.tenant_id}:{document_id}")
    content, mime, name = await validated_document(file)
    try:
        return await run_in_threadpool(manager.stage, tenant_id=principal.tenant_id,
            document_id=str(document_id), content=content, mime=mime, filename=name)
    except IngestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/admin/documents/{document_id}/file")
def admin_download_document(request: Request, document_id: UUID,
    principal: Principal = Depends(auth_guard)):
    manager = _managed_context(request, str(document_id), principal)
    document_id = uuid5(NAMESPACE_URL, f"medicalcare-managed:{principal.tenant_id}:{document_id}")
    try:
        content, manifest = manager.download(tenant_id=principal.tenant_id, document_id=str(document_id))
        return Response(content, media_type=manifest["mime_type"], headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc


@router.post("/admin/documents/{document_id}/process")
def admin_process_document(request: Request, document_id: UUID,
    principal: Principal = Depends(auth_guard)):
    manager = _managed_context(request, str(document_id), principal)
    document_id = uuid5(NAMESPACE_URL, f"medicalcare-managed:{principal.tenant_id}:{document_id}")
    try:
        return manager.process(tenant_id=principal.tenant_id, document_id=str(document_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Document not found") from exc
    except (IngestConflict, ValueError) as exc:
        raise HTTPException(status_code=409, detail="Document processing failed or conflicts") from exc


@router.delete("/admin/documents/{document_id}")
def admin_delete_document(request: Request, document_id: UUID,
    principal: Principal = Depends(auth_guard)):
    manager = _managed_context(request, str(document_id), principal)
    document_id = uuid5(NAMESPACE_URL, f"medicalcare-managed:{principal.tenant_id}:{document_id}")
    try:
        manager.delete(tenant_id=principal.tenant_id, document_id=str(document_id), actor_id=principal.subject)
        return {"processing_status": "deleted"}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail="Managed document ownership required") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail="Document is still processing") from exc


def _service(request: Request) -> CanonicalRagService:
    return request.app.state.container.rag_service


def _lifecycle(request: Request) -> RagLifecycle:
    secret = get_auth_settings().jwt_secret
    if not secret:
        raise HTTPException(status_code=503, detail="Lifecycle authentication is unavailable")
    return RagLifecycle(_service(request), cursor_secret=secret.encode())


def _manager(principal: Principal, tenant_id: str) -> LifecycleActor:
    require_tenant(principal, tenant_id)
    require_role(principal, {"admin"})
    require_scope(principal, "internal:write")
    require_scope(principal, "rag:manage")
    if principal.credential_type != "jwt":
        raise HTTPException(status_code=403, detail="A personal admin JWT is required")
    return LifecycleActor(subject=principal.subject, tenant_id=tenant_id, can_manage=True)


def _governance_response(document) -> GovernanceResponse:
    governance = document.governance
    return GovernanceResponse(
        document_id=document.document_id,
        tenant_id=document.tenant_id,
        version=governance.version,
        classification=governance.classification,
        approval_status=governance.approval_status,
        approval_revision=governance.approval_revision,
        approval_reason=governance.approval_reason,
        reviewed_by=governance.reviewed_by,
        reviewed_at=governance.reviewed_at,
        effective_from=governance.effective_from,
        policy_version=governance.policy_version,
    )


def _authorize_governance(principal: Principal, tenant_id: str, *, decision: bool) -> None:
    require_tenant(principal, tenant_id)
    require_personal_identity(principal)
    if decision:
        require_role(principal, {"admin", "clinical_reviewer"})
        require_scope(principal, "rag:review")
    else:
        require_role(principal, {"admin", "knowledge_manager", "clinician"})
        require_scope(principal, "rag:submit")


def _transition_governance(
    request: Request,
    document_id: str,
    payload: GovernanceTransitionRequest,
    principal: Principal,
    *,
    action: str,
) -> GovernanceResponse:
    _authorize_governance(principal, payload.tenant_id, decision=action != "submit")
    try:
        document = _service(request).transition_governance(
            tenant_id=payload.tenant_id,
            document_id=document_id,
            action=action,
            actor_id=principal.subject,
            reason=payload.reason,
            expected_revision=payload.expected_revision,
            classification=payload.classification,
            effective_from=payload.effective_from.isoformat() if payload.effective_from else None,
        )
    except IngestConflict as exc:
        raise HTTPException(status_code=409, detail="Governance transition or revision conflict") from exc
    return _governance_response(document)


@router.get("/health", dependencies=[Depends(auth_guard)])
def rag_health(request: Request):
    settings = request.app.state.container.settings
    return {
        "status": "ok",
        "enabled": True,
        "vector_backend": "qdrant",
        "collection": settings.qdrant_collection,
        "embedding_model": "BAAI/bge-m3",
        "metadata_backend": "postgresql",
    }


@router.post("/ingest", response_model=RagIngestResponse, dependencies=[Depends(internal_auth_guard)])
def rag_ingest(request: RagIngestRequest | None = None):
    raise HTTPException(
        status_code=400,
        detail="Batch dataset ingestion was retired. Use /v1/rag/upload for canonical document ingestion.",
    )


@router.post("/upload", response_model=RagUploadResponse, dependencies=[Depends(internal_auth_guard)])
async def rag_upload(
    request: Request,
    file: UploadFile = File(...),
    tenant_id: str = Form("default"),
    principal: Principal = Depends(internal_auth_guard),
):
    require_tenant(principal, tenant_id)
    content, mime, name = await validated_document(file)
    observer = getattr(request.app.state.container, 'rag_ingestion_observer', None)
    started, outcome, chunks = perf_counter(), 'error', 0
    try:
        result = await run_in_threadpool(_service(request).ingest,
            tenant_id=tenant_id,
            source_name=name,
            content=content,
            content_type=mime,
        )
        outcome = 'deduplicated' if result.deduplicated else 'prepared' if result.prepared else 'indexed'
        chunks = 0 if result.deduplicated else result.chunks_indexed
    except ValueError as exc:
        outcome = 'invalid'
        raise HTTPException(status_code=400, detail="Invalid or unreadable document") from exc
    except IngestConflict as exc:
        outcome = 'conflict'
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    finally:
        if observer is not None:
            observer.record(outcome=outcome, seconds=perf_counter() - started, chunks=chunks)
    return RagUploadResponse(
        document_id=result.document.document_id,
        status="deduplicated" if result.deduplicated else "prepared" if result.prepared else "indexed",
        source_uri=result.document.raw_uri,
        deduplicated=result.deduplicated,
    )


@router.post("/documents/{document_id}/review/submit", response_model=GovernanceResponse)
def submit_document_review(
    request: Request, document_id: str, payload: GovernanceTransitionRequest,
    principal: Principal = Depends(auth_guard),
):
    return _transition_governance(request, document_id, payload, principal, action="submit")


@router.post("/documents/{document_id}/review/approve", response_model=GovernanceResponse)
def approve_document_review(
    request: Request, document_id: str, payload: GovernanceTransitionRequest,
    principal: Principal = Depends(auth_guard),
):
    return _transition_governance(request, document_id, payload, principal, action="approve")


@router.post("/documents/{document_id}/review/reject", response_model=GovernanceResponse)
def reject_document_review(
    request: Request, document_id: str, payload: GovernanceTransitionRequest,
    principal: Principal = Depends(auth_guard),
):
    return _transition_governance(request, document_id, payload, principal, action="reject")


@router.post("/documents/{document_id}/review/revoke", response_model=GovernanceResponse)
def revoke_document_review(
    request: Request, document_id: str, payload: GovernanceTransitionRequest,
    principal: Principal = Depends(auth_guard),
):
    return _transition_governance(request, document_id, payload, principal, action="revoke")


@router.put("/documents/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
async def rag_update_document(
    request: Request,
    document_id: str,
    file: UploadFile = File(...),
    tenant_id: str = Form("default"),
    reindex: bool = Form(True),
    principal: Principal = Depends(internal_auth_guard),
):
    _manager(principal, tenant_id)
    if not reindex:
        raise HTTPException(status_code=422, detail="Replacement requires indexing")
    content, mime, _ = await validated_document(file)
    try:
        result = _service(request).prepare_replace(tenant_id=tenant_id,
            current_document_id=document_id, content=content, content_type=mime)
    except IngestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return RagDocumentMutationResponse(status="prepared", document_id=result.document.document_id,
        tenant_id=tenant_id, source_uri=result.document.raw_uri, num_chunks=result.chunks_indexed)


@router.delete("/documents/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
def rag_delete_document(request: Request, document_id: str, tenant_id: str = "default",
                        principal: Principal = Depends(internal_auth_guard)):
    actor = _manager(principal, tenant_id)
    if not _service(request).retire_version(tenant_id=tenant_id, document_id=document_id,
                                           actor_id=actor.subject, reason_code="admin_retire"):
        raise HTTPException(status_code=409, detail="Only a non-current owned version can be retired")
    return RagDocumentMutationResponse(status="retired", document_id=document_id, tenant_id=tenant_id)


@router.post("/reindex/document/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
def rag_reindex_document(request: Request, document_id: str, tenant_id: str = "default",
                         principal: Principal = Depends(internal_auth_guard)):
    _manager(principal, tenant_id)
    try:
        result = _service(request).prepare_reindex(tenant_id=tenant_id, current_document_id=document_id)
    except IngestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return RagDocumentMutationResponse(status="prepared", document_id=result.document.document_id,
        tenant_id=tenant_id, source_uri=result.document.raw_uri, num_chunks=result.chunks_indexed)


@router.post("/documents/{document_id}/promote", response_model=RagDocumentMutationResponse,
             dependencies=[Depends(internal_auth_guard)])
def rag_promote_document(request: Request, document_id: str, tenant_id: str,
                         expected_revision: int, principal: Principal = Depends(internal_auth_guard)):
    actor = _manager(principal, tenant_id)
    try:
        promoted = _service(request).promote_prepared(tenant_id=tenant_id,
            document_id=document_id, expected_revision=expected_revision, actor_id=actor.subject)
    except IngestConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not promoted:
        raise HTTPException(status_code=409, detail="Promotion version conflict")
    return RagDocumentMutationResponse(status="promoted", document_id=document_id, tenant_id=tenant_id)


@router.get("/admin/legacy-documents", dependencies=[Depends(internal_auth_guard)])
def rag_legacy_inventory(request: Request, tenant_id: str, after_id: str = "", limit: int = 100,
                         principal: Principal = Depends(internal_auth_guard)):
    actor = _manager(principal, tenant_id)
    return _lifecycle(request).legacy_inventory_page(actor=actor, tenant_id=tenant_id,
                                                      after_id=after_id, limit=limit)


@router.get("/admin/legacy-documents/{document_id}/plan", dependencies=[Depends(internal_auth_guard)])
def rag_legacy_backfill_plan(request: Request, document_id: str, tenant_id: str,
                             declared_current_id: str, principal: Principal = Depends(internal_auth_guard)):
    actor = _manager(principal, tenant_id)
    return _lifecycle(request).plan_legacy_backfill(actor=actor, tenant_id=tenant_id,
        document_id=document_id, declared_current_id=declared_current_id)


@router.post("/admin/legacy-documents/{document_id}/backfill", dependencies=[Depends(internal_auth_guard)])
def rag_legacy_backfill(request: Request, document_id: str, tenant_id: str,
                        declared_current_id: str, plan_token: str,
                        principal: Principal = Depends(internal_auth_guard)):
    actor = _manager(principal, tenant_id)
    try:
        return _lifecycle(request).backfill_legacy(actor=actor, tenant_id=tenant_id,
            document_id=document_id, declared_current_id=declared_current_id, plan_token=plan_token)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail="Backfill plan authorization failed") from exc


@router.get("/admin/reconcile/page", dependencies=[Depends(internal_auth_guard)])
def rag_reconcile_page(request: Request, tenant_id: str, cursor: str | None = None,
                       limit: int = 100, principal: Principal = Depends(internal_auth_guard)):
    actor = _manager(principal, tenant_id)
    try:
        return _lifecycle(request).scan_page(actor=actor, tenant_id=tenant_id,
                                              cursor=cursor, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/admin/orphan-inventory/{surface}", dependencies=[Depends(internal_auth_guard)])
def rag_orphan_inventory_page(request: Request, surface: str, tenant_id: str,
                              cursor: str | None = None, limit: int = 50,
                              principal: Principal = Depends(internal_auth_guard)):
    actor = _manager(principal, tenant_id)
    secret = get_auth_settings().jwt_secret
    if not secret:
        raise HTTPException(status_code=503, detail="Lifecycle authentication is unavailable")
    inventory = RagOrphanInventory(_service(request), cursor_secret=secret.encode())
    try:
        return inventory.scan_page(actor=actor, tenant_id=tenant_id, surface=surface,
                                   cursor=cursor, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/reindex/tenant", dependencies=[Depends(internal_auth_guard)])
def rag_reindex_tenant(request: RagReindexTenantRequest):
    raise HTTPException(status_code=501, detail="Tenant reindexing is not implemented in Phase 2")


@router.get("/admin/sync-check", response_model=RagSyncCheckResponse, dependencies=[Depends(internal_auth_guard)])
def rag_admin_sync_check(request: Request, tenant_id: str = "default", sample_size: int = 50,
                         limit: int = 20000, principal: Principal = Depends(internal_auth_guard)):
    require_tenant(principal, tenant_id)
    if not 1 <= sample_size <= 1000 or not 1 <= limit <= 20000:
        raise HTTPException(status_code=422, detail="Invalid reconciliation bounds")
    report = _service(request).reconcile(tenant_id=tenant_id, limit=limit, dry_run=True)
    return RagSyncCheckResponse(
        status="truncated" if report["truncated"] else "ok",
        tenant_id=tenant_id,
        collection_name=request.app.state.container.settings.qdrant_collection,
        db_chunk_count=report["db_chunk_count"], qdrant_point_count=report["qdrant_point_count"],
        orphan_chunks_count=len(report["orphan_chunks"]), orphan_vectors_count=len(report["orphan_vectors"]),
        orphan_chunks=report["orphan_chunks"][:sample_size],
        orphan_vectors=report["orphan_vectors"][:sample_size], sample_size=sample_size, limit=limit,
    )


@router.post("/chat", response_model=RagChatResponse)
def rag_chat(request: Request, payload: RagChatRequest, principal: Principal = Depends(auth_guard)):
    require_scope(principal, "rag:read")
    require_role(principal, {"clinical_user", "clinician", "admin", "service"})
    require_tenant(principal, payload.tenant_id)
    try:
        result = _service(request).answer(
            tenant_id=payload.tenant_id,
            question=payload.question,
            top_k=payload.top_k or 5,
            principal_ids=(principal.subject,),
            roles=tuple(principal.roles),
            **({"retrieval_filters": RetrievalFilters(tenant_id=payload.tenant_id,
                document_ids=tuple(payload.document_ids) if payload.document_ids else None,
                languages=tuple(payload.languages) if payload.languages else None,
                specialties=tuple(payload.specialties) if payload.specialties else None,
                publishers=tuple(payload.publishers) if payload.publishers else None)}
               if any((payload.document_ids, payload.languages, payload.specialties, payload.publishers)) else {}),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RagRetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail="RAG retrieval is temporarily unavailable") from exc
    return RagChatResponse(
        answer=result.answer,
        contexts=[
            {
                "chunk_id": item.chunk.chunk_id,
                "document_id": item.chunk.document_id,
                "score": item.score,
            }
            for item in result.contexts
        ],
        citations=[asdict(citation) for citation in result.citations],
        insufficient_evidence=result.insufficient_evidence,
    )
