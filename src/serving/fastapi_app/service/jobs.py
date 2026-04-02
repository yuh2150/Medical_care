import json
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from .database import InferenceJob


def create_job(session: Session, job_id: str, input_uri: str) -> InferenceJob:
    job = InferenceJob(
        job_id=job_id,
        status="queued",
        input_uri=input_uri,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    session.add(job)
    session.commit()
    return job


def update_job(
    session: Session,
    job_id: str,
    status: str,
    predictions: Optional[dict] = None,
    report_uri: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Optional[InferenceJob]:
    job = session.get(InferenceJob, job_id)
    if not job:
        return None
    job.status = status
    if predictions is not None:
        job.predictions = json.dumps(predictions)
    if report_uri is not None:
        job.report_uri = report_uri
    if error_message is not None:
        job.error_message = error_message
    job.updated_at = datetime.utcnow()
    session.commit()
    return job
