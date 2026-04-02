import json
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from serving.fastapi_app.dependencies.auth import auth_guard
from serving.fastapi_app.schemas.inference import ImagePredictResponse, JobCreateResponse, JobResultResponse, JobStatusResponse
from serving.fastapi_app.service.inference import run_image_inference
from serving.fastapi_app.service.database import get_session, init_db
from serving.fastapi_app.service.jobs import create_job
from serving.fastapi_app.service.storage import upload_bytes
from serving.batch.worker import run_inference_job

router = APIRouter(prefix="/v1", tags=["inference"], dependencies=[Depends(auth_guard)])


@router.on_event("startup")
def _init_db():
    init_db()


@router.post("/jobs", response_model=JobCreateResponse)
async def create_inference_job(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported")

    job_id = uuid.uuid4().hex
    content = await file.read()
    object_key = f"inference/{job_id}/{file.filename}"
    input_uri = upload_bytes(content, object_key, content_type=file.content_type)

    create_job(session, job_id=job_id, input_uri=input_uri)
    run_inference_job.delay(job_id, input_uri)

    return JobCreateResponse(
        job_id=job_id,
        status="queued",
        input_uri=input_uri,
        created_at=datetime.utcnow(),
    )


@router.post("/predict", response_model=ImagePredictResponse)
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported")

    content = await file.read()
    object_key = f"predict/{uuid.uuid4().hex}/{file.filename}"
    input_uri = upload_bytes(content, object_key, content_type=file.content_type)

    try:
        payload = run_image_inference(input_uri)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ImagePredictResponse(
        input_uri=input_uri,
        predictions=payload,
        duration_ms=float(payload.get("duration_ms", 0.0)),
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, session: Session = Depends(get_session)):
    job = session.get(type("InferenceJobProxy", (), {}), None)
    job = session.get(__import__("serving.fastapi_app.service.database", fromlist=["InferenceJob"]).InferenceJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(
        job_id=job.job_id,
        status=job.status,
        updated_at=job.updated_at,
        error_message=job.error_message,
    )


@router.get("/jobs/{job_id}/result", response_model=JobResultResponse)
async def get_job_result(job_id: str, session: Session = Depends(get_session)):
    job = session.get(__import__("serving.fastapi_app.service.database", fromlist=["InferenceJob"]).InferenceJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResultResponse(
        job_id=job.job_id,
        status=job.status,
        predictions=json.loads(job.predictions) if job.predictions else None,
        report_uri=job.report_uri,
        updated_at=job.updated_at,
    )
