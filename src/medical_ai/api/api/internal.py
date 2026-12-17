import os

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from medical_ai.api.dependencies.auth import Principal, internal_auth_guard, require_role, require_scope, require_tenant
from medical_ai.api.dependencies.container import get_container
from medical_ai.application.training_workflows import TrainingUnavailable, trigger_training_job
from medical_ai.platform.audit import log_audit_event
from medical_ai.platform.persistence.inference_inventory import InferenceOrphanInventory
from medical_ai.platform.persistence.sqlalchemy_jobs import get_engine

router = APIRouter(prefix="/internal", tags=["internal"], dependencies=[Depends(internal_auth_guard)])


class ModelReloadRequest(BaseModel):
    model_name: str | None = None
    model_alias: str | None = None
    model_uri: str | None = None


class ModelPromoteRequest(BaseModel):
    model_name: str
    model_version: str
    alias: str = "champion"
    stage: str | None = None
    archive_existing_versions: bool = True
    tracking_uri: str | None = None


class ModelSwitchRequest(BaseModel):
    model_name: str | None = None
    model_alias: str | None = None
    model_uri: str | None = None
    reason: str | None = None


def require_model_release_operations():
    if os.getenv("MODEL_RELEASE_OPERATIONS_ENABLED", "false").lower() != "true":
        raise HTTPException(status_code=503, detail="Model release operations disabled pending approved release workflow.")


@router.post("/models/reload")
def reload_model(request: ModelReloadRequest, container=Depends(get_container)):
    require_model_release_operations()
    container.model_predictor.set_override(
        model_uri=request.model_uri,
        model_name=request.model_name,
        model_alias=request.model_alias,
    )
    container.model_predictor.reload()
    container.model_predictor.load()
    payload = {"status": "ok", "model": container.model_predictor.status()}
    log_audit_event("model_reload", payload)
    return payload


@router.post("/models/switch")
def switch_model(request: ModelSwitchRequest, container=Depends(get_container)):
    require_model_release_operations()
    container.model_predictor.set_override(
        model_uri=request.model_uri,
        model_name=request.model_name,
        model_alias=request.model_alias,
    )
    container.model_predictor.load()
    payload = {
        "status": "ok",
        "reason": request.reason,
        "model": container.model_predictor.status(),
    }
    log_audit_event("model_switch", payload)
    return payload


@router.post("/models/promote")
def promote_model(request: ModelPromoteRequest, container=Depends(get_container)):
    require_model_release_operations()
    container.model_registry.set_alias(
        model_name=request.model_name,
        model_version=request.model_version,
        alias=request.alias,
        tracking_uri=request.tracking_uri,
    )
    if request.stage:
        container.model_registry.transition_stage(
            model_name=request.model_name,
            model_version=request.model_version,
            stage=request.stage,
            archive_existing_versions=request.archive_existing_versions,
            tracking_uri=request.tracking_uri,
        )
    payload = {
        "status": "ok",
        "model_name": request.model_name,
        "model_version": request.model_version,
        "alias": request.alias,
        "stage": request.stage,
    }
    log_audit_event("model_promote", payload)
    return payload


class TrainRequest(BaseModel):
    reason: str | None = Field(default=None, description="Optional retrain reason")


@router.post("/train")
def trigger_train(request: TrainRequest):
    try:
        return trigger_training_job(reason=request.reason)
    except TrainingUnavailable:
        raise HTTPException(status_code=503, detail="Training disabled; no job was created.") from None


@router.get("/debug/model")
def debug_model(container=Depends(get_container)):
    env = (container.settings.environment if hasattr(container, "settings") else os.getenv("ENVIRONMENT", "local")).strip().lower()
    if env in {"prod", "production", "staging"}:
        raise HTTPException(status_code=404, detail="Not found")
    return {"status": "ok", "model": container.model_predictor.status()}


@router.get("/inference/orphan-inventory")
def inference_orphan_inventory(
    tenant_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    principal: Principal = Depends(internal_auth_guard),
    container=Depends(get_container),
):
    require_tenant(principal, tenant_id)
    require_role(principal, {"admin"})
    require_scope(principal, "internal:write")
    require_scope(principal, "rag:manage")
    if principal.credential_type != "jwt":
        raise HTTPException(status_code=403, detail="A personal admin JWT is required")
    engine = get_engine(container.settings)
    try:
        return InferenceOrphanInventory(engine, container.object_store).scan(tenant_id=tenant_id, limit=limit)
    finally:
        engine.dispose()
