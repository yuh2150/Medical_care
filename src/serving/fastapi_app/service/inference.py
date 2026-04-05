from typing import Optional

from observability.tracing import trace_function
from services.inference import InferenceApplicationService

_inference_service = InferenceApplicationService()


def _resolve_model_uri(
    *,
    model_uri_override: Optional[str] = None,
    model_alias_override: Optional[str] = None,
) -> Optional[str]:
    return _inference_service.resolve_model_uri(
        model_uri_override=model_uri_override,
        model_alias_override=model_alias_override,
    )


def _resolve_model_alias(model_alias_override: Optional[str] = None) -> str:
    return _inference_service.resolve_model_alias(model_alias_override)


def _load_mlflow_model(
    *,
    model_uri_override: Optional[str] = None,
    model_alias_override: Optional[str] = None,
) -> Optional[object]:
    try:
        return _inference_service.load_model(
            model_uri_override=model_uri_override,
            model_alias_override=model_alias_override,
        )
    except Exception as exc:  # noqa: BLE001
        from observability.logging_config import get_logger

        get_logger(__name__).error("mlflow_model_load_failed", error=str(exc))
        return None


def _record_prediction_metrics(payload: dict):
    _inference_service.record_prediction_metrics(payload)


@trace_function("run_image_inference", attributes={"component": "ml_pipeline", "stage": "prediction"})
def run_image_inference(
    image_path: str,
    *,
    model_uri_override: Optional[str] = None,
    model_alias_override: Optional[str] = None,
) -> dict:
    return _inference_service.predict_from_uri(
        image_path,
        model_uri_override=model_uri_override,
        model_alias_override=model_alias_override,
    )


def reload_model_cache() -> None:
    _inference_service.reload_model_cache()


def set_model_override(
    *,
    model_uri: Optional[str] = None,
    model_name: Optional[str] = None,
    model_alias: Optional[str] = None,
) -> None:
    _inference_service.set_model_override(
        model_uri=model_uri,
        model_name=model_name,
        model_alias=model_alias,
    )


def get_model_status() -> dict:
    return _inference_service.get_model_status()
