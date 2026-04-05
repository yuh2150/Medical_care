from __future__ import annotations

import os
import threading
import time
from typing import Optional

import pandas as pd

from observability.config import ObservabilitySettings
from observability.logging_config import get_logger
from observability.metrics import ObservabilityMetrics


class InferenceApplicationService:
    """Shared inference service for both FastAPI and batch worker.

    This service centralizes model URI resolution, model caching, prediction,
    and observability metrics to avoid duplicate logic across transports.
    """

    def __init__(self):
        self._logger = get_logger(__name__)
        settings = ObservabilitySettings()
        self._settings = settings
        self._metrics = ObservabilityMetrics(namespace=settings.service_name.replace("-", "_"))

        self._model = None
        self._model_uri: Optional[str] = None
        self._model_lock = threading.Lock()

        self._model_override_uri: Optional[str] = None
        self._model_override_name: Optional[str] = None
        self._model_override_alias: Optional[str] = None

    def resolve_model_uri(
        self,
        *,
        model_uri_override: Optional[str] = None,
        model_alias_override: Optional[str] = None,
    ) -> Optional[str]:
        if self._model_override_uri:
            return self._model_override_uri
        if model_uri_override:
            return model_uri_override

        model_uri = os.getenv("MODEL_URI")
        if model_uri:
            return model_uri

        model_name = self._model_override_name or os.getenv("MODEL_NAME", "ham10000-vit")
        alias = model_alias_override or self._model_override_alias or os.getenv("MODEL_ALIAS", "champion")
        return f"models:/{model_name}@{alias}" if model_name else None

    def resolve_model_alias(self, model_alias_override: Optional[str] = None) -> str:
        if model_alias_override:
            return model_alias_override
        return self._model_override_alias or os.getenv("MODEL_ALIAS", "champion")

    def _load_model(
        self,
        *,
        model_uri_override: Optional[str] = None,
        model_alias_override: Optional[str] = None,
    ):
        model_uri = self.resolve_model_uri(
            model_uri_override=model_uri_override,
            model_alias_override=model_alias_override,
        )
        if not model_uri:
            return None

        if self._model is not None and self._model_uri == model_uri:
            return self._model

        with self._model_lock:
            if self._model is not None and self._model_uri == model_uri:
                return self._model

            import mlflow.pyfunc

            self._model = mlflow.pyfunc.load_model(model_uri)
            self._model_uri = model_uri
            self._logger.info("mlflow_model_loaded", model_uri=model_uri)
            return self._model

    def load_model(
        self,
        *,
        model_uri_override: Optional[str] = None,
        model_alias_override: Optional[str] = None,
    ):
        return self._load_model(
            model_uri_override=model_uri_override,
            model_alias_override=model_alias_override,
        )

    def _record_prediction_metrics(self, payload: dict, *, model_alias_override: Optional[str] = None) -> None:
        if not isinstance(payload, dict):
            return

        label = payload.get("pred_label") or payload.get("label") or payload.get("prediction")
        if label is None:
            return

        confidence = payload.get("pred_confidence")
        if confidence is None:
            confidence = payload.get("score") or payload.get("probability")

        try:
            conf_value = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            conf_value = None

        self._metrics.record_prediction(
            model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
            model_alias=self.resolve_model_alias(model_alias_override),
            label=str(label),
            service=self._settings.service_name,
            confidence=conf_value,
        )

    def record_prediction_metrics(self, payload: dict, *, model_alias_override: Optional[str] = None) -> None:
        self._record_prediction_metrics(payload, model_alias_override=model_alias_override)

    def predict_from_uri(
        self,
        image_path: str,
        *,
        model_uri_override: Optional[str] = None,
        model_alias_override: Optional[str] = None,
    ) -> dict:
        model = self._load_model(
            model_uri_override=model_uri_override,
            model_alias_override=model_alias_override,
        )
        if model is None:
            raise RuntimeError("MODEL_URI not configured or model failed to load")

        start = time.perf_counter()
        result = model.predict(pd.DataFrame({"image_path": [image_path]}))
        duration = time.perf_counter() - start

        self._metrics.record_inference(
            model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
            model_alias=self.resolve_model_alias(model_alias_override),
            duration=duration,
            service=self._settings.service_name,
            success=True,
        )

        payload = result.to_dict(orient="records")[0]
        self._record_prediction_metrics(payload, model_alias_override=model_alias_override)
        payload["duration_ms"] = duration * 1000
        return payload

    def reload_model_cache(self) -> None:
        self._model = None
        self._model_uri = None

    def set_model_override(
        self,
        *,
        model_uri: Optional[str] = None,
        model_name: Optional[str] = None,
        model_alias: Optional[str] = None,
    ) -> None:
        self._model_override_uri = model_uri
        self._model_override_name = model_name
        self._model_override_alias = model_alias
        self.reload_model_cache()

    def get_model_status(self) -> dict:
        return {
            "model_uri": self.resolve_model_uri(),
            "model_name": self._model_override_name or os.getenv("MODEL_NAME", "ham10000-vit"),
            "model_alias": self._model_override_alias or os.getenv("MODEL_ALIAS", "champion"),
            "loaded": self._model is not None,
        }
