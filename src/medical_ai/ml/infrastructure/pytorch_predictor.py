from __future__ import annotations

import threading
import time
from typing import Any

import pandas as pd

from medical_ai.ml.domain.models import ModelIdentity, PredictionResult, ResolvedImage
from medical_ai.ml.domain.ports import ModelPredictorPort, ModelResolverPort
from medical_ai.platform.observability.logging_config import get_logger


class MlflowPyfuncPredictor(ModelPredictorPort):
    """Cached MLflow pyfunc predictor with explicit output normalization."""

    def __init__(
        self,
        *,
        resolver: ModelResolverPort,
        model_uri: str | None = None,
        model_name: str = "skin22-efficientnet-b0",
        model_alias: str | None = "champion",
    ) -> None:
        self._resolver = resolver
        self._configured_uri = model_uri
        self._configured_name = model_name
        self._configured_alias = model_alias
        self._model: Any | None = None
        self._identity: ModelIdentity | None = None
        self._lock = threading.Lock()
        self._logger = get_logger(__name__)

    def predict_image(self, image: ResolvedImage, *, request_id: str | None = None) -> PredictionResult:
        model, identity = self._load_with_identity()
        started = time.perf_counter()
        raw = model.predict(pd.DataFrame({"image_path": [image.local_path]}))
        duration_ms = (time.perf_counter() - started) * 1000
        return self._normalize_result(raw, identity=identity, request_id=request_id, duration_ms=duration_ms)

    def load(self) -> object | None:
        return self._load_with_identity()[0]

    def reload(self) -> None:
        with self._lock:
            self._model = None
            self._identity = None

    def set_override(self, *, model_uri: str | None, model_name: str | None, model_alias: str | None) -> None:
        with self._lock:
            self._configured_uri = model_uri
            if model_name:
                self._configured_name = model_name
            self._configured_alias = model_alias
            self._model = None
            self._identity = None

    def status(self) -> dict:
        identity = self._identity
        return {
            "model_uri": identity.uri if identity else self._configured_uri,
            "model_name": identity.name if identity else self._configured_name,
            "model_version": identity.version if identity else None,
            "model_alias": identity.alias if identity else self._configured_alias,
            "loaded": self._model is not None,
        }

    def _load_with_identity(self) -> tuple[Any, ModelIdentity]:
        if self._model is not None and self._identity is not None:
            return self._model, self._identity
        with self._lock:
            if self._model is not None and self._identity is not None:
                return self._model, self._identity
            identity = self._resolver.resolve(
                model_uri=self._configured_uri,
                model_name=self._configured_name,
                model_alias=self._configured_alias,
            )
            import mlflow.pyfunc

            self._model = mlflow.pyfunc.load_model(identity.uri)
            self._identity = identity
            self._logger.info(
                "mlflow_model_loaded",
                model_name=identity.name,
                model_version=identity.version,
                model_alias=identity.alias,
            )
            return self._model, identity

    @staticmethod
    def _normalize_result(
        raw: Any,
        *,
        identity: ModelIdentity,
        request_id: str | None,
        duration_ms: float,
    ) -> PredictionResult:
        if isinstance(raw, pd.DataFrame):
            if len(raw.index) != 1:
                raise ValueError("Model must return exactly one prediction for one image")
            row = raw.iloc[0].to_dict()
        elif isinstance(raw, dict):
            row = raw
        else:
            raise TypeError("MLflow model returned an unsupported prediction type")
        probabilities = {
            key.removeprefix("prob_"): float(value)
            for key, value in row.items()
            if key.startswith("prob_") and value is not None
        }
        predicted_class = str(
            row.get("pred_label") or row.get("label") or max(probabilities, key=probabilities.get, default="unknown")
        )
        confidence = float(row.get("pred_confidence") or probabilities.get(predicted_class, 0.0))
        return PredictionResult(
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=probabilities,
            status=row.get("status", "PREDICTED"),
            calibration_status=row.get("calibration_status", "CALIBRATION_UNAVAILABLE"),
            calibrated_confidence=row.get("calibrated_confidence"),
            abstained=row.get("status") == "ABSTAINED",
            abstention_reasons=("MODEL_NOT_QUALIFIED",) if row.get("status") == "ABSTAINED" else (),
            model=identity,
            request_id=request_id,
            duration_ms=duration_ms,
        )
