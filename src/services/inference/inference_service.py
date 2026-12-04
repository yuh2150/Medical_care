"""Deprecated compatibility facade for the pre-Phase-3 inference import path."""

from __future__ import annotations

from medical_ai.core.settings import ApplicationSettings
from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.domain.models import ImageInput
from medical_ai.ml.infrastructure.mlflow_registry import MlflowModelResolver
from medical_ai.ml.infrastructure.pytorch_predictor import MlflowPyfuncPredictor
from medical_ai.platform.storage.s3_object_store import S3ObjectStore


class InferenceApplicationService:
    """Delegate legacy callers to the canonical ML serving application service."""

    def __init__(self) -> None:
        settings = ApplicationSettings.from_env()
        self._predictor = MlflowPyfuncPredictor(
            resolver=MlflowModelResolver(tracking_uri=settings.mlflow_tracking_uri),
            model_uri=settings.model_uri,
            model_name=settings.model_name,
            model_alias=settings.model_alias,
        )
        self._predict_image = PredictImage(predictor=self._predictor, object_store=S3ObjectStore(settings))

    def load_model(self, **_: str | None) -> object | None:
        return self._predictor.load()

    def predict_from_uri(self, image_path: str, **_: str | None) -> dict:
        image = ImageInput.from_object_uri(image_path) if image_path.startswith("s3://") else ImageInput.from_local_path(image_path)
        return self._predict_image.execute(image).to_dict()

    def reload_model_cache(self) -> None:
        self._predictor.reload()

    def set_model_override(
        self,
        *,
        model_uri: str | None = None,
        model_name: str | None = None,
        model_alias: str | None = None,
    ) -> None:
        self._predictor.set_override(model_uri=model_uri, model_name=model_name, model_alias=model_alias)

    def get_model_status(self) -> dict:
        return self._predictor.status()
