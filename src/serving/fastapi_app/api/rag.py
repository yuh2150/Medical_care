from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from observability.logging_config import get_logger
from rag.core.exceptions import RagIndexNotReadyError
from rag.pipeline.admin_service import RagAdminService
from rag.pipeline.rag_pipeline import get_default_rag_pipeline
from serving.fastapi_app.dependencies.auth import auth_guard, internal_auth_guard
from serving.fastapi_app.schemas.rag import (
    RagChatRequest,
    RagChatResponse,
    RagDocumentMutationResponse,
    RagIngestRequest,
    RagIngestResponse,
    RagReindexTenantRequest,
    RagSyncCheckResponse,
    RagUploadResponse,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/v1/rag", tags=["rag"], dependencies=[Depends(auth_guard)])


@router.get("/health")
def rag_health():
    pipeline = get_default_rag_pipeline()
    ready = (pipeline.settings.index_dir / "manifest.json").exists()
    return {
        "status": "ok" if ready else "not_ready",
        "enabled": pipeline.settings.enabled,
        "docs_path": str(pipeline.settings.docs_path),
        "index_dir": str(pipeline.settings.index_dir),
    }


@router.post("/ingest", response_model=RagIngestResponse, dependencies=[Depends(internal_auth_guard)])
def rag_ingest(request: RagIngestRequest | None = None):
    pipeline = get_default_rag_pipeline()
    req = request or RagIngestRequest()
    payload = pipeline.ingest(document_id=req.document_id, batch_size=req.batch_size, tenant_id=req.tenant_id)
    return RagIngestResponse(**payload)


@router.post("/upload", response_model=RagUploadResponse, dependencies=[Depends(internal_auth_guard)])
async def rag_upload(file: UploadFile = File(...), tenant_id: str = Form("default")):
    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is required")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    pipeline = get_default_rag_pipeline()
    payload = pipeline.upload(
        file_name=file.filename,
        content=content,
        content_type=file.content_type or "application/pdf",
        tenant_id=tenant_id,
    )
    return RagUploadResponse(**payload)


@router.put("/documents/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
async def rag_update_document(
    document_id: str,
    file: UploadFile = File(...),
    tenant_id: str = Form("default"),
    reindex: bool = Form(True),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is required")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    pipeline = get_default_rag_pipeline()
    payload = pipeline.update_document(
        document_id,
        file_name=file.filename,
        content=content,
        content_type=file.content_type or "application/pdf",
        tenant_id=tenant_id,
        reindex=bool(reindex),
    )
    return RagDocumentMutationResponse(**payload)


@router.delete("/documents/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
def rag_delete_document(document_id: str, tenant_id: str = "default"):
    pipeline = get_default_rag_pipeline()
    payload = pipeline.delete_document(document_id, tenant_id=tenant_id)
    return RagDocumentMutationResponse(**payload)


@router.post("/reindex/document/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
def rag_reindex_document(document_id: str, tenant_id: str = "default"):
    pipeline = get_default_rag_pipeline()
    payload = pipeline.reindex_document(document_id, tenant_id=tenant_id)
    return RagDocumentMutationResponse(**payload)


@router.post("/reindex/tenant", dependencies=[Depends(internal_auth_guard)])
def rag_reindex_tenant(request: RagReindexTenantRequest):
    pipeline = get_default_rag_pipeline()
    return pipeline.reindex_tenant(request.tenant_id, batch_size=request.batch_size)


@router.get("/admin/sync-check", response_model=RagSyncCheckResponse, dependencies=[Depends(internal_auth_guard)])
def rag_admin_sync_check(tenant_id: str = "default", sample_size: int = 50, limit: int = 20000):
    service = RagAdminService()
    payload = service.check_sync(tenant_id=tenant_id, sample_size=sample_size, limit=limit)
    return RagSyncCheckResponse(**payload)


@router.post("/chat", response_model=RagChatResponse)
def rag_chat(request: RagChatRequest):
    pipeline = get_default_rag_pipeline()
    try:
        answer = pipeline.ask(request.question, top_k=request.top_k, tenant_id=request.tenant_id)
    except RagIndexNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("rag_chat_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return RagChatResponse(answer=answer.answer, contexts=answer.contexts)
