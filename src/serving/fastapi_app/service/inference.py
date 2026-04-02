import os
import time
from typing import Optional

import pandas as pd

from observability.config import ObservabilitySettings
from observability.logging_config import get_logger
from observability.metrics import ObservabilityMetrics
from observability.tracing import trace_function

logger = get_logger(__name__)
settings = ObservabilitySettings()
metrics = ObservabilityMetrics(namespace=settings.service_name.replace("-", "_"))

_model = None
_model_uri: Optional[str] = None
_model_override_uri: Optional[str] = None
_model_override_name: Optional[str] = None
_model_override_alias: Optional[str] = None


def _resolve_model_uri(
    *,
    model_uri_override: Optional[str] = None,
    model_alias_override: Optional[str] = None,
) -> Optional[str]:
    if _model_override_uri:
        return _model_override_uri
    if model_uri_override:
        return model_uri_override
    model_uri = os.getenv("MODEL_URI")
    if model_uri:
        return model_uri
    model_name = _model_override_name or os.getenv("MODEL_NAME", "ham10000-vit")
    alias = model_alias_override or _model_override_alias or os.getenv("MODEL_ALIAS", "champion")
    return f"models:/{model_name}@{alias}" if model_name else None


def _resolve_model_alias(model_alias_override: Optional[str] = None) -> str:
    if model_alias_override:
        return model_alias_override
    return _model_override_alias or os.getenv("MODEL_ALIAS", "champion")


def _load_mlflow_model(
    *,
    model_uri_override: Optional[str] = None,
    model_alias_override: Optional[str] = None,
) -> Optional[object]:
    global _model
    global _model_uri

    model_uri = _resolve_model_uri(
        model_uri_override=model_uri_override,
        model_alias_override=model_alias_override,
    )
    if not model_uri:
        return None
    if _model is not None and _model_uri == model_uri:
        return _model

    try:
        import mlflow.pyfunc

        _model = mlflow.pyfunc.load_model(model_uri)
        _model_uri = model_uri
        logger.info("mlflow_model_loaded", model_uri=model_uri)
        return _model
    except Exception as exc:  # noqa: BLE001
        logger.error("mlflow_model_load_failed", error=str(exc))
        return None


def _record_prediction_metrics(payload: dict):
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
    metrics.record_prediction(
        model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
        model_alias=_resolve_model_alias(),
        label=str(label),
        service=settings.service_name,
        confidence=conf_value,
    )


@trace_function("run_image_inference", attributes={"component": "ml_pipeline", "stage": "prediction"})
def run_image_inference(
    image_path: str,
    *,
    model_uri_override: Optional[str] = None,
    model_alias_override: Optional[str] = None,
) -> dict:
    model = _load_mlflow_model(
        model_uri_override=model_uri_override,
        model_alias_override=model_alias_override,
    )
    if model is None:
        raise RuntimeError("MODEL_URI not configured or model failed to load")

    start = time.perf_counter()
    result = model.predict(pd.DataFrame({"image_path": [image_path]}))
    duration = time.perf_counter() - start

    metrics.record_inference(
        model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
        model_alias=_resolve_model_alias(model_alias_override),
        duration=duration,
        service=settings.service_name,
        success=True,
    )

    payload = result.to_dict(orient="records")[0]
    _record_prediction_metrics(payload)
    payload["duration_ms"] = duration * 1000
    return payload


def reload_model_cache() -> None:
    global _model
    global _model_uri
    _model = None
    _model_uri = None


def set_model_override(
    *,
    model_uri: Optional[str] = None,
    model_name: Optional[str] = None,
    model_alias: Optional[str] = None,
) -> None:
    global _model_override_uri
    global _model_override_name
    global _model_override_alias

    _model_override_uri = model_uri
    _model_override_name = model_name
    _model_override_alias = model_alias
    reload_model_cache()


def get_model_status() -> dict:
    model_uri = _resolve_model_uri()
    return {
        "model_uri": model_uri,
        "model_name": _model_override_name or os.getenv("MODEL_NAME", "ham10000-vit"),
        "model_alias": _model_override_alias or os.getenv("MODEL_ALIAS", "champion"),
        "loaded": _model is not None,
    }
