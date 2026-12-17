from datetime import datetime

from pydantic import BaseModel, Field


class JobCreateResponse(BaseModel):
    job_id: str
    status: str
    input_uri: str
    image_id: str | None = None
    created_at: datetime


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    updated_at: datetime
    error_message: str | None = None


class JobResultResponse(BaseModel):
    job_id: str
    status: str
    predictions: dict | None = None
    report_uri: str | None = None
    gradcam_artifact_id: str | None = None
    updated_at: datetime


class JobCreateRequest(BaseModel):
    client_id: str | None = Field(default=None, description="Optional client identifier")


class ImagePredictResponse(BaseModel):
    input_uri: str
    predictions: dict
    duration_ms: float
    image_id: str | None = None
    inference_id: str | None = None
    status: str = "PREDICTED"
    predicted_class: str | None = None
    confidence: float | None = None
    raw_model_score: float | None = None
    calibrated_confidence: float | None = None
    calibration_status: str | None = None
    abstained: bool = False
    abstention_reason: str | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    auxiliary_predictions: dict = Field(default_factory=dict)
    class_details: list[dict] = Field(default_factory=list)
    uncertainty: dict = Field(default_factory=dict)
    model_name: str | None = None
    model_version: str | None = None
    model_alias: str | None = None
    inference_timestamp: datetime | None = None
    request_id: str | None = None
    model_artifact_hash: str | None = None
    preprocessing_version: str | None = None
    preprocessing_artifact_hash: str | None = None
    ood_status: str = "OOD_NOT_VALIDATED"
    ood_score: float | None = None
    reliability_policy_version: str = "vision-reliability-v1"
    abstention_reasons: list[str] = Field(default_factory=list)
    gradcam_artifact_id: str | None = None
    explanation_status: str | None = None
    requires_review: bool = True
    warnings: list[str] = Field(default_factory=list)
