from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class JobCreateResponse(BaseModel):
    job_id: str
    status: str
    input_uri: str
    created_at: datetime


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    updated_at: datetime
    error_message: Optional[str] = None


class JobResultResponse(BaseModel):
    job_id: str
    status: str
    predictions: Optional[dict] = None
    report_uri: Optional[str] = None
    updated_at: datetime


class JobCreateRequest(BaseModel):
    client_id: Optional[str] = Field(default=None, description="Optional client identifier")


class ImagePredictResponse(BaseModel):
    input_uri: str
    predictions: dict
    duration_ms: float
