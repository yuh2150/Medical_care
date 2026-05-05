from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from observability.logging_config import get_logger
from src.agents.rags.orchestration.ingestion_entrypoint import build_request
from src.agents.rags.services.rag_ingestion_service import RagIngestionService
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


def _not_implemented(feature: str) -> None:
    raise HTTPException(
        status_code=501,
        detail=f"RAG feature '{feature}' is not implemented in src/rags yet",
    )


@router.get("/health")
def rag_health():
    request = build_request(None)
    index_dir = Path(request.persist_directory)
    ready = index_dir.exists() and any(index_dir.iterdir())
    return {
        "status": "ok" if ready else "not_ready",
        "enabled": True,
        "docs_path": request.dataset_subfolder,
        "index_dir": request.persist_directory,
    }


@router.post("/ingest", response_model=RagIngestResponse, dependencies=[Depends(internal_auth_guard)])
def rag_ingest(request: RagIngestRequest | None = None):
    req = request or RagIngestRequest()
    if req.document_id:
        raise HTTPException(
            status_code=400,
            detail="document_id incremental ingestion is not implemented in src/rags yet",
        )

    params = req.model_dump(exclude_none=True)
    ingestion_request = build_request(params)
    payload = RagIngestionService().run(request=ingestion_request)
    return RagIngestResponse(
        status=payload["status"],
        docs_path=ingestion_request.dataset_subfolder,
        index_dir=ingestion_request.persist_directory,
        num_files=payload["total_documents"],
        num_chunks=payload["total_chunks"],
        tenant_id=payload.get("tenant_id"),
    )


@router.post("/upload", response_model=RagUploadResponse, dependencies=[Depends(internal_auth_guard)])
async def rag_upload(file: UploadFile = File(...), tenant_id: str = Form("default")):
    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is required")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    _not_implemented("upload")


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

    _not_implemented("update_document")


@router.delete("/documents/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
def rag_delete_document(document_id: str, tenant_id: str = "default"):
    _not_implemented("delete_document")


@router.post("/reindex/document/{document_id}", response_model=RagDocumentMutationResponse, dependencies=[Depends(internal_auth_guard)])
def rag_reindex_document(document_id: str, tenant_id: str = "default"):
    _not_implemented("reindex_document")


@router.post("/reindex/tenant", dependencies=[Depends(internal_auth_guard)])
def rag_reindex_tenant(request: RagReindexTenantRequest):
    params = request.model_dump(exclude_none=True)
    params["overwrite"] = True
    ingestion_request = build_request(params)
    return RagIngestionService().run(request=ingestion_request)


@router.get("/admin/sync-check", response_model=RagSyncCheckResponse, dependencies=[Depends(internal_auth_guard)])
def rag_admin_sync_check(tenant_id: str = "default", sample_size: int = 50, limit: int = 20000):
    _not_implemented("admin_sync_check")


@router.post("/chat", response_model=RagChatResponse)
def rag_chat(request: RagChatRequest):
    logger.warning(
        "rag_chat_not_implemented tenant=%s top_k=%s",
        request.tenant_id,
        request.top_k,
    )
    _not_implemented("chat")
