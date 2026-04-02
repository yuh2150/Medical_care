import json
import os
import time
from typing import Dict, Optional
from urllib.parse import urlparse

from celery import Celery
import pandas as pd

from observability.config import ObservabilitySettings
from observability.logging_config import get_logger, setup_logging
from observability.metrics import ObservabilityMetrics
from observability.tracing import init_tracer, trace_function
from serving.fastapi_app.service.database import get_engine
from serving.fastapi_app.service.jobs import update_job

settings = ObservabilitySettings()
setup_logging(settings)
init_tracer(settings)
metrics = ObservabilityMetrics(namespace=settings.service_name.replace("-", "_"))
logger = get_logger(__name__)

celery_app = Celery(
    "medicalcare-worker",
    broker=os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0"),
    backend=os.getenv("CELERY_BACKEND_URL", "redis://localhost:6379/1"),
)


def _resolve_model_uri() -> str:
    model_uri = os.getenv("MODEL_URI")
    if model_uri:
        return model_uri
    model_name = os.getenv("MODEL_NAME", "ham10000-vit")
    model_alias = os.getenv("MODEL_ALIAS", "champion")
    return f"models:/{model_name}@{model_alias}"


def _resolve_model_alias() -> str:
    return os.getenv("MODEL_ALIAS", "champion")


def _get_queue_length() -> Optional[float]:
    queue_name = os.getenv("CELERY_QUEUE", "celery")
    broker_url = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    parsed = urlparse(broker_url)

    if parsed.scheme.startswith("redis"):
        try:
            import redis

            client = redis.Redis(host=parsed.hostname, port=parsed.port or 6379, db=int(parsed.path.lstrip("/") or 0))
            return float(client.llen(queue_name))
        except Exception as exc:  # noqa: BLE001
            logger.warning("queue_length_redis_unavailable", error=str(exc))

    try:
        inspector = celery_app.control.inspect()
        active = inspector.active() or {}
        reserved = inspector.reserved() or {}
        scheduled = inspector.scheduled() or {}

        def _count(payload: dict) -> int:
            return sum(len(items or []) for items in payload.values())

        return float(_count(active) + _count(reserved) + _count(scheduled))
    except Exception as exc:  # noqa: BLE001
        logger.warning("queue_length_inspect_unavailable", error=str(exc))
        return None


def _load_model():
    import mlflow.pyfunc

    model_uri = _resolve_model_uri()
    if not model_uri:
        raise RuntimeError("MODEL_URI is not configured")
    return mlflow.pyfunc.load_model(model_uri)


def _generate_gradcam_stub() -> str:
    return ""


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


@celery_app.task(name="run_inference_job")
@trace_function("run_inference_job", attributes={"component": "batch_inference"})
def run_inference_job(job_id: str, input_uri: str) -> Dict:
    engine = get_engine()
    model = _load_model()
    start = time.perf_counter()
    queue_length = _get_queue_length()
    if queue_length is not None:
        metrics.set_queue_length(queue=os.getenv("CELERY_QUEUE", "celery"), length=queue_length, service=settings.service_name)

    try:
        df = pd.DataFrame({"image_path": [input_uri]})
        result = model.predict(df)
        duration = time.perf_counter() - start
        payload = result.to_dict(orient="records")[0]
        payload["duration_ms"] = duration * 1000
        report_uri = _generate_gradcam_stub()

        metrics.record_inference(
            model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
            model_alias=_resolve_model_alias(),
            duration=duration,
            service=settings.service_name,
            success=True,
        )
        _record_prediction_metrics(payload)

        with engine.begin() as conn:
            update_job(conn, job_id, status="completed", predictions=payload, report_uri=report_uri)

        metrics.push_metrics(
            settings.metrics_pushgateway_url,
            job=settings.metrics_pushgateway_job,
            instance=settings.metrics_pushgateway_instance,
        )
        return payload
    except Exception as exc:  # noqa: BLE001
        metrics.record_inference(
            model_name=os.getenv("MODEL_NAME", "ham10000-vit"),
            model_alias=_resolve_model_alias(),
            duration=time.perf_counter() - start,
            service=settings.service_name,
            success=False,
        )
        metrics.push_metrics(
            settings.metrics_pushgateway_url,
            job=settings.metrics_pushgateway_job,
            instance=settings.metrics_pushgateway_instance,
        )
        logger.exception("batch_inference_failed", job_id=job_id, error=str(exc))
        with engine.begin() as conn:
            update_job(conn, job_id, status="failed", error_message=str(exc))
        raise
