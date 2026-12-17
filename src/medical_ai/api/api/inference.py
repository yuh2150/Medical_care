import hashlib
import logging
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, File, Header, HTTPException, Request, Response, UploadFile

from medical_ai.api.dependencies.auth import (
    Principal,
    auth_guard,
    require_personal_identity,
    require_role,
    require_scope,
)
from medical_ai.api.dependencies.container import get_container
from medical_ai.api.dependencies.uploads import validated_skin_image
from medical_ai.api.schemas.inference import (
    ImagePredictResponse,
    JobCreateResponse,
    JobResultResponse,
    JobStatusResponse,
)
from medical_ai.domain.jobs import InferenceJob, JobPersistenceConflict
from medical_ai.ml.domain.models import ImageInput

router = APIRouter(prefix="/v1", tags=["inference"], dependencies=[Depends(auth_guard)])
logger = logging.getLogger(__name__)


@router.post("/jobs", response_model=JobCreateResponse)
async def create_inference_job(
    file: UploadFile = File(...),
    container=Depends(get_container),
    principal: Principal = Depends(auth_guard),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    require_scope(principal, "ml:infer")
    require_role(principal, {"clinical_user", "clinician", "admin", "service"})
    require_personal_identity(principal)
    content, mime, suffix = await validated_skin_image(file)
    key_hash = None
    request_hash = None
    if idempotency_key is not None:
        if not 1 <= len(idempotency_key) <= 128:
            raise HTTPException(status_code=422, detail="Invalid Idempotency-Key")
        key_hash = hashlib.sha256(f"{principal.tenant_id}\0{principal.subject}\0{idempotency_key}".encode()).hexdigest()
        request_hash = hashlib.sha256(content).hexdigest()
        with container.unit_of_work() as uow:
            existing = uow.jobs.find_by_idempotency_hash(key_hash)
        if existing:
            if existing.request_hash != request_hash:
                raise HTTPException(status_code=409, detail="Idempotency-Key reused with different image")
            return JobCreateResponse(
                job_id=existing.job_id,
                status="queued",
                input_uri=f"image:{existing.job_id}",
                image_id=existing.job_id,
                created_at=existing.created_at,
            )
    job_id = uuid.uuid4().hex
    tenant_namespace = hashlib.sha256(principal.tenant_id.encode()).hexdigest()
    object_key = f"inference/{tenant_namespace}/{job_id}/image{suffix}"
    input_uri = container.object_store.put_bytes(content, object_key, content_type=mime)
    now = datetime.now(UTC)
    try:
        with container.unit_of_work() as uow:
            uow.jobs.add(
                InferenceJob(
                    job_id=job_id,
                    status="queued",
                    input_uri=input_uri,
                    created_at=now,
                    updated_at=now,
                    tenant_id=principal.tenant_id,
                    owner_id=principal.subject,
                    idempotency_hash=key_hash,
                    request_hash=request_hash,
                )
            )
            uow.commit()
    except JobPersistenceConflict:
        if key_hash is None:
            raise
        with container.unit_of_work() as uow:
            existing = uow.jobs.find_by_idempotency_hash(key_hash)
        if existing is None:
            raise
        if existing.request_hash != request_hash:
            raise HTTPException(status_code=409, detail="Idempotency-Key reused with different image") from None
        return JobCreateResponse(
            job_id=existing.job_id,
            status="queued",
            input_uri=f"image:{existing.job_id}",
            image_id=existing.job_id,
            created_at=existing.created_at,
        )
    try:
        container.enqueue_inference_job(job_id, input_uri)
    except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
        logger.warning("inference_dispatch_deferred job_id=%s error_type=%s", job_id, type(exc).__name__)

    return JobCreateResponse(
        job_id=job_id,
        status="queued",
        input_uri=f"image:{job_id}",
        image_id=job_id,
        created_at=now,
    )


@router.post("/predict", response_model=ImagePredictResponse)
async def predict_image(
    request: Request,
    file: UploadFile = File(...),
    container=Depends(get_container),
    principal: Principal = Depends(auth_guard),
):
    require_scope(principal, "ml:infer")
    require_role(principal, {"clinical_user", "clinician", "admin", "service"})
    content, mime, suffix = await validated_skin_image(file)
    image_id = uuid.uuid4().hex
    tenant_namespace = hashlib.sha256(principal.tenant_id.encode()).hexdigest()
    object_key = f"predict/{tenant_namespace}/{image_id}/image{suffix}"
    input_uri = container.object_store.put_bytes(content, object_key, content_type=mime)

    try:
        service = getattr(container, "skin_analysis_service", None)
        if service is not None:
            analysis = service.analyze(
                tenant_id=principal.tenant_id,
                image=ImageInput.from_object_uri(input_uri),
                request_id=request.headers.get("X-Request-ID"),
            )
            result = analysis.prediction
        else:
            analysis = None
            result = container.predict_image.execute(
                ImageInput.from_object_uri(input_uri),
                request_id=request.headers.get("X-Request-ID"),
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="Inference service unavailable") from exc

    if result is None:
        return ImagePredictResponse(
            input_uri=f"image:{image_id}",
            image_id=image_id,
            inference_id=analysis.inference_id if analysis else None,
            status=analysis.status if analysis else "MODEL_UNAVAILABLE",
            predictions={},
            duration_ms=0.0,
            gradcam_artifact_id=analysis.gradcam_artifact_id if analysis else None,
            explanation_status=analysis.explanation_status if analysis else "EXPLANATION_UNAVAILABLE",
            warnings=list(analysis.warnings) if analysis else ["Model runtime is unavailable."],
        )
    return ImagePredictResponse(
        input_uri=f"image:{image_id}",
        image_id=image_id,
        inference_id=analysis.inference_id if analysis else result.request_id,
        status=analysis.status if analysis else result.status,
        predictions=result.to_public_dict(),
        auxiliary_predictions=result.auxiliary_predictions,
        class_details=result.class_details,
        uncertainty=result.uncertainty,
        duration_ms=float(result.duration_ms or 0.0),
        predicted_class=result.predicted_class,
        confidence=result.confidence,
        raw_model_score=result.raw_model_score,
        calibrated_confidence=result.calibrated_confidence,
        calibration_status=result.calibration_status,
        abstained=result.abstained,
        abstention_reason=result.abstention_reason,
        probabilities=result.probabilities,
        model_name=result.model.name,
        model_version=result.model.version,
        model_alias=result.model.alias,
        inference_timestamp=result.inference_timestamp,
        request_id=result.request_id,
        model_artifact_hash=result.model_artifact_hash,
        preprocessing_version=result.preprocessing_version,
        preprocessing_artifact_hash=result.preprocessing_artifact_hash,
        ood_status=result.ood_status,
        ood_score=result.ood_score,
        reliability_policy_version=result.reliability_policy_version,
        abstention_reasons=list(result.abstention_reasons),
        gradcam_artifact_id=analysis.gradcam_artifact_id if analysis else None,
        explanation_status=analysis.explanation_status if analysis else None,
        requires_review=analysis.requires_review if analysis else True,
        warnings=list(analysis.warnings if analysis else result.warnings),
    )


@router.get("/vision/artifacts/{artifact_id}")
async def get_vision_artifact(
    artifact_id: str,
    container=Depends(get_container),
    principal: Principal = Depends(auth_guard),
):
    require_scope(principal, "ml:infer")
    require_role(principal, {"clinical_user", "clinician", "admin", "service"})
    service = getattr(container, "skin_analysis_service", None)
    content = service.get_gradcam(tenant_id=principal.tenant_id, artifact_id=artifact_id) if service else None
    if content is None:
        raise HTTPException(status_code=404, detail="Vision artifact not found")
    return Response(content=content, media_type="image/png")


@router.delete("/vision/artifacts/{artifact_id}", status_code=204)
async def delete_vision_artifact(
    artifact_id: str,
    container=Depends(get_container),
    principal: Principal = Depends(auth_guard),
):
    require_scope(principal, "ml:infer")
    require_role(principal, {"admin", "service"})
    service = getattr(container, "skin_analysis_service", None)
    deleted = (
        service.delete_artifact(
            tenant_id=principal.tenant_id,
            artifact_id=artifact_id,
        )
        if service
        else False
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Vision artifact not found")
    return Response(status_code=204)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, container=Depends(get_container), principal: Principal = Depends(auth_guard)):
    require_scope(principal, "ml:infer")
    require_role(principal, {"clinical_user", "clinician", "admin", "service"})
    require_personal_identity(principal)
    with container.unit_of_work() as uow:
        job = uow.jobs.get(job_id)
    if not job or job.tenant_id != principal.tenant_id or job.owner_id != principal.subject:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        job_id=job.job_id,
        status=job.status,
        updated_at=job.updated_at,
        error_message=job.error_message,
    )


@router.get("/jobs/{job_id}/result", response_model=JobResultResponse)
async def get_job_result(job_id: str, container=Depends(get_container), principal: Principal = Depends(auth_guard)):
    require_scope(principal, "ml:infer")
    require_role(principal, {"clinical_user", "clinician", "admin", "service"})
    require_personal_identity(principal)
    with container.unit_of_work() as uow:
        job = uow.jobs.get(job_id)
    if not job or job.tenant_id != principal.tenant_id or job.owner_id != principal.subject:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResultResponse(
        job_id=job.job_id,
        status=job.status,
        predictions=job.predictions,
        report_uri=None,
        gradcam_artifact_id=job.report_uri,
        updated_at=job.updated_at,
    )
