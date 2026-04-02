import os
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from serving.fastapi_app.dependencies.auth import internal_auth_guard
from serving.fastapi_app.service.inference import (
    get_model_status,
    reload_model_cache,
    set_model_override,
    _load_mlflow_model,
)
from serving.fastapi_app.service.registry import set_model_alias, transition_model_stage
from serving.fastapi_app.service.audit import log_audit_event
from serving.fastapi_app.service.workflows import trigger_training_job

router = APIRouter(prefix="/internal", tags=["internal"], dependencies=[Depends(internal_auth_guard)])


class ModelReloadRequest(BaseModel):
    model_name: Optional[str] = None
    model_alias: Optional[str] = None
    model_uri: Optional[str] = None


class ModelPromoteRequest(BaseModel):
    model_name: str
    model_version: str
    alias: str = "champion"
    stage: Optional[str] = None
    archive_existing_versions: bool = True
    tracking_uri: Optional[str] = None


class ModelSwitchRequest(BaseModel):
    model_name: Optional[str] = None
    model_alias: Optional[str] = None
    model_uri: Optional[str] = None
    reason: Optional[str] = None


@router.post("/models/reload")
def reload_model(request: ModelReloadRequest):
    if request.model_uri:
        os.environ["MODEL_URI"] = request.model_uri
        os.environ.pop("MODEL_NAME", None)
        os.environ.pop("MODEL_ALIAS", None)
    else:
        os.environ.pop("MODEL_URI", None)
        if request.model_name:
            os.environ["MODEL_NAME"] = request.model_name
        if request.model_alias:
            os.environ["MODEL_ALIAS"] = request.model_alias

    set_model_override(model_uri=None, model_name=None, model_alias=None)
    reload_model_cache()
    _load_mlflow_model()
    payload = {"status": "ok", "model": get_model_status()}
    log_audit_event("model_reload", payload)
    return payload


@router.post("/models/switch")
def switch_model(request: ModelSwitchRequest):
    set_model_override(
        model_uri=request.model_uri,
        model_name=request.model_name,
        model_alias=request.model_alias,
    )
    _load_mlflow_model()
    payload = {
        "status": "ok",
        "reason": request.reason,
        "model": get_model_status(),
    }
    log_audit_event("model_switch", payload)
    return payload


@router.post("/models/promote")
def promote_model(request: ModelPromoteRequest):
    set_model_alias(
        model_name=request.model_name,
        model_version=request.model_version,
        alias=request.alias,
        tracking_uri=request.tracking_uri,
    )
    if request.stage:
        transition_model_stage(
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
    reason: Optional[str] = Field(default=None, description="Optional retrain reason")


@router.post("/train")
def trigger_train(request: TrainRequest):
    job = trigger_training_job(reason=request.reason)
    log_audit_event("train_triggered", job)
    return job


@router.get("/debug/model")
def debug_model():
    return {"status": "ok", "model": get_model_status()}
