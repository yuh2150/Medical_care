from functools import lru_cache
from urllib.parse import urlparse

from celery import Celery
from sqlalchemy.exc import SQLAlchemyError

from medical_ai.bootstrap.worker import create_worker_container
from medical_ai.core.settings import ApplicationSettings
from medical_ai.ml.domain.models import ImageInput
from medical_ai.platform.observability.config import ObservabilitySettings
from medical_ai.platform.observability.logging_config import get_logger, setup_logging
from medical_ai.platform.observability.metrics import ObservabilityMetrics
from medical_ai.platform.observability.tracing import init_tracer, trace_function
from medical_ai.platform.persistence.job_delivery import JobDelivery
from medical_ai.platform.persistence.sqlalchemy_jobs import get_engine

runtime_settings = ApplicationSettings.from_env()

settings = ObservabilitySettings()
setup_logging(settings)
init_tracer(settings)
metrics = ObservabilityMetrics(namespace=settings.service_name.replace("-", "_"))
logger = get_logger(__name__)

celery_app = Celery(
    "medicalcare-worker",
    broker=runtime_settings.celery_broker_url,
    backend=runtime_settings.celery_backend_url,
)
celery_app.conf.beat_schedule = {
    "recover-and-dispatch-inference-jobs": {
        "task": "recover_and_dispatch_inference_jobs", "schedule": 15.0,
    },
}


@lru_cache(maxsize=1)
def _delivery() -> JobDelivery:
    return JobDelivery(get_engine(runtime_settings), lambda job_id, uri: run_inference_job.delay(job_id, uri))


def _get_queue_length() -> float | None:
    queue_name = runtime_settings.celery_queue
    broker_url = runtime_settings.celery_broker_url
    parsed = urlparse(broker_url)

    if parsed.scheme.startswith("redis"):
        try:
            import redis

            client = redis.Redis(host=parsed.hostname, port=parsed.port or 6379, db=int(parsed.path.lstrip("/") or 0))
            return float(client.llen(queue_name))
        except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
            logger.warning("queue_length_redis_unavailable", error_type=type(exc).__name__)

    try:
        inspector = celery_app.control.inspect()
        active = inspector.active() or {}
        reserved = inspector.reserved() or {}
        scheduled = inspector.scheduled() or {}

        def _count(payload: dict) -> int:
            return sum(len(items or []) for items in payload.values())

        return float(_count(active) + _count(reserved) + _count(scheduled))
    except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
        logger.warning("queue_length_inspect_unavailable", error_type=type(exc).__name__)
        return None


@celery_app.task(name="recover_and_dispatch_inference_jobs", autoretry_for=(SQLAlchemyError,),
                 retry_backoff=True, retry_backoff_max=60, retry_kwargs={"max_retries": 5})
def recover_and_dispatch_inference_jobs() -> dict:
    delivery = _delivery()
    recovered = delivery.recover()
    published = delivery.dispatch()
    return {"recovered": recovered, "published": published}


@celery_app.task(name="run_inference_job", acks_late=True, reject_on_worker_lost=True,
                 soft_time_limit=600, time_limit=660, autoretry_for=(SQLAlchemyError,),
                 retry_backoff=True, retry_backoff_max=60, retry_kwargs={"max_retries": 5})
@trace_function("run_inference_job", attributes={"component": "batch_inference"})
def run_inference_job(job_id: str, input_uri: str) -> dict:
    delivery = _delivery()
    token = delivery.claim(job_id, input_uri)
    if token is None:
        return {"status": "already_claimed"}
    container = create_worker_container()
    queue_length = _get_queue_length()
    if queue_length is not None:
        metrics.set_queue_length(queue=runtime_settings.celery_queue, length=queue_length, service=settings.service_name)

    try:
        with container.unit_of_work() as uow:
            job = uow.jobs.get(job_id)
        if job is None or not job.tenant_id:
            raise RuntimeError("Inference job tenant context is unavailable")
        if container.skin_analysis_service is not None:
            analysis = container.skin_analysis_service.analyze(
                tenant_id=job.tenant_id,
                image=ImageInput.from_object_uri(input_uri),
                request_id=job_id,
            )
            payload = analysis.to_dict()
            report_uri = analysis.gradcam_artifact_id
        else:
            payload = container.predict_image.execute(
                ImageInput.from_object_uri(input_uri), request_id=job_id,
            ).to_dict()
            report_uri = None

        delivery.finish(job_id, token, predictions=payload, report_uri=report_uri)

        metrics.push_metrics(
            settings.metrics_pushgateway_url,
            job=settings.metrics_pushgateway_job,
            instance=settings.metrics_pushgateway_instance,
        )
        return payload
    except SQLAlchemyError:
        # Let Celery retry DB failures; the lease sweeper handles exhausted retries.
        raise
    except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
        metrics.push_metrics(
            settings.metrics_pushgateway_url,
            job=settings.metrics_pushgateway_job,
            instance=settings.metrics_pushgateway_instance,
        )
        logger.error("batch_inference_failed", job_id=job_id, error_type=type(exc).__name__)
        delivery.finish(job_id, token, error_message="Inference failed")
        return {"status": "retry_scheduled"}
