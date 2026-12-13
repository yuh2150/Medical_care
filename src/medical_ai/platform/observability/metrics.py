"""Prometheus metrics helpers and FastAPI middleware."""

import logging
import time
from typing import ClassVar

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest, push_to_gateway
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

logger = logging.getLogger(__name__)


class ObservabilityMetrics:
    _instances: ClassVar[dict[str, "ObservabilityMetrics"]] = {}

    def __new__(cls, namespace: str = "ml_service"):
        if namespace in cls._instances:
            return cls._instances[namespace]
        inst = super().__new__(cls)
        cls._instances[namespace] = inst
        return inst

    def __init__(self, namespace: str = "ml_service"):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        # HTTP layer
        self.request_counter = Counter(
            "http_requests_total",
            "Total HTTP requests",
            ["method", "path", "status", "service"],
            namespace=namespace,
        )
        self.request_latency = Histogram(
            "http_request_latency_seconds",
            "Request latency in seconds",
            ["method", "path", "service"],
            namespace=namespace,
            buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
        )
        self.request_errors = Counter(
            "http_request_errors_total",
            "Total HTTP errors (4xx/5xx)",
            ["method", "path", "status", "service"],
            namespace=namespace,
        )

        # Model inference
        self.inference_latency = Histogram(
            "ml_inference_seconds",
            "Model inference duration in seconds",
            ["model_name", "model_alias", "status", "service"],
            namespace=namespace,
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
        )
        self.inference_counter = Counter(
            "ml_inference_total",
            "Total model inference calls",
            ["model_name", "model_alias", "status", "service"],
            namespace=namespace,
        )

        # Prediction distribution
        self.prediction_counter = Counter(
            "ml_prediction_total",
            "Total predictions by label",
            ["model_name", "model_alias", "label", "service"],
            namespace=namespace,
        )
        self.prediction_confidence = Histogram(
            "ml_prediction_confidence",
            "Prediction confidence values",
            ["model_name", "model_alias", "label", "service"],
            namespace=namespace,
            buckets=(0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99),
        )
        self.vision_outcome = Counter(
            "vision_outcome_total",
            "Trustworthy vision outcomes without image or subject identifiers",
            ["outcome", "service"],
            namespace=namespace,
        )
        self.vision_explanation = Counter(
            "vision_explanation_total",
            "Vision explanation generation outcomes",
            ["status", "service"],
            namespace=namespace,
        )

        # Model performance (offline/async evaluation)
        self.model_accuracy = Gauge(
            "ml_model_accuracy",
            "Model accuracy",
            ["model_name", "model_alias", "service"],
            namespace=namespace,
        )
        self.model_f1 = Gauge(
            "ml_model_f1",
            "Model macro F1",
            ["model_name", "model_alias", "service"],
            namespace=namespace,
        )
        self.model_recall = Gauge(
            "ml_model_recall",
            "Model macro recall",
            ["model_name", "model_alias", "service"],
            namespace=namespace,
        )
        self.model_topk_accuracy = Gauge(
            "ml_model_topk_accuracy",
            "Model top-k accuracy",
            ["model_name", "model_alias", "service"],
            namespace=namespace,
        )

        # Queue length (batch/celery)
        self.queue_length = Gauge(
            "ml_queue_length",
            "Queue length for inference workers",
            ["queue", "service"],
            namespace=namespace,
        )

        # Feature distribution (optional offline proxy)
        self.feature_distribution = Gauge(
            "ml_feature_distribution",
            "Feature distribution proxy",
            ["feature", "service"],
            namespace=namespace,
        )

        # Drift metrics (offline pipeline)
        self.data_drift_share = Gauge(
            "ml_data_drift_share",
            "Share of drifted columns in metadata",
            ["dataset", "service"],
            namespace=namespace,
        )
        self.data_drift_passed = Gauge(
            "ml_data_drift_passed",
            "Data drift gate passed (1) or failed (0)",
            ["dataset", "service"],
            namespace=namespace,
        )
        self.prediction_drift_score = Gauge(
            "ml_prediction_drift_score",
            "Prediction drift score",
            ["model_name", "model_alias", "method", "service"],
            namespace=namespace,
        )
        self.prediction_drift_passed = Gauge(
            "ml_prediction_drift_passed",
            "Prediction drift gate passed (1) or failed (0)",
            ["model_name", "model_alias", "method", "service"],
            namespace=namespace,
        )

    def observe_request(self, method: str, path: str, status_code: int, duration: float, service: str):
        status = str(status_code)
        self.request_counter.labels(method=method, path=path, status=status, service=service).inc()
        self.request_latency.labels(method=method, path=path, service=service).observe(duration)
        if int(status_code) >= 400:
            self.request_errors.labels(method=method, path=path, status=status, service=service).inc()

    def record_inference(
        self,
        model_name: str,
        duration: float,
        service: str,
        success: bool = True,
        model_alias: str = "unknown",
    ):
        status = "success" if success else "failure"
        self.inference_latency.labels(
            model_name=model_name,
            model_alias=model_alias,
            status=status,
            service=service,
        ).observe(duration)
        self.inference_counter.labels(
            model_name=model_name,
            model_alias=model_alias,
            status=status,
            service=service,
        ).inc()

    def record_prediction(
        self,
        model_name: str,
        label: str,
        service: str,
        confidence: float | None = None,
        model_alias: str = "unknown",
    ):
        self.prediction_counter.labels(
            model_name=model_name,
            model_alias=model_alias,
            label=label,
            service=service,
        ).inc()
        if confidence is not None:
            self.prediction_confidence.labels(
                model_name=model_name,
                model_alias=model_alias,
                label=label,
                service=service,
            ).observe(confidence)

    def record_prediction_counts(self, model_name: str, counts: dict, service: str, model_alias: str = "unknown"):
        for label, count in counts.items():
            try:
                value = float(count)
            except (TypeError, ValueError):
                continue
            if value <= 0:
                continue
            self.prediction_counter.labels(
                model_name=model_name,
                model_alias=model_alias,
                label=str(label),
                service=service,
            ).inc(value)

    def record_vision_outcome(self, *, outcome: str, explanation_status: str, service: str) -> None:
        self.vision_outcome.labels(outcome=outcome, service=service).inc()
        self.vision_explanation.labels(status=explanation_status, service=service).inc()

    def set_model_performance(
        self,
        model_name: str,
        service: str,
        *,
        model_alias: str = "unknown",
        accuracy: float | None = None,
        macro_f1: float | None = None,
        macro_recall: float | None = None,
        topk_accuracy: float | None = None,
    ):
        if accuracy is not None:
            self.model_accuracy.labels(model_name=model_name, model_alias=model_alias, service=service).set(accuracy)
        if macro_f1 is not None:
            self.model_f1.labels(model_name=model_name, model_alias=model_alias, service=service).set(macro_f1)
        if macro_recall is not None:
            self.model_recall.labels(model_name=model_name, model_alias=model_alias, service=service).set(macro_recall)
        if topk_accuracy is not None:
            self.model_topk_accuracy.labels(
                model_name=model_name,
                model_alias=model_alias,
                service=service,
            ).set(topk_accuracy)

    def set_queue_length(self, queue: str, length: float, service: str):
        self.queue_length.labels(queue=queue, service=service).set(length)

    def set_feature_distribution(self, feature: str, value: float, service: str):
        self.feature_distribution.labels(feature=feature, service=service).set(value)

    def set_data_drift(self, dataset: str, drift_share: float, passed: bool, service: str):
        self.data_drift_share.labels(dataset=dataset, service=service).set(drift_share)
        self.data_drift_passed.labels(dataset=dataset, service=service).set(1.0 if passed else 0.0)

    def set_prediction_drift(
        self,
        model_name: str,
        method: str,
        score: float,
        passed: bool,
        service: str,
        model_alias: str = "unknown",
    ):
        self.prediction_drift_score.labels(
            model_name=model_name,
            model_alias=model_alias,
            method=method,
            service=service,
        ).set(score)
        self.prediction_drift_passed.labels(
            model_name=model_name,
            model_alias=model_alias,
            method=method,
            service=service,
        ).set(
            1.0 if passed else 0.0
        )

    def push_metrics(self, gateway_url: str | None, job: str, instance: str | None = None):
        if not gateway_url:
            return
        grouping_key = {"instance": instance} if instance else None
        try:
            if grouping_key:
                push_to_gateway(gateway_url, job=job, grouping_key=grouping_key)
            else:
                push_to_gateway(gateway_url, job=job)
        except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
            logger.warning("pushgateway_unavailable", extra={"error": str(exc), "gateway_url": gateway_url})

    def router(self, path: str = "/metrics") -> APIRouter:
        router = APIRouter()

        @router.get(path, include_in_schema=False)
        def metrics_endpoint():
            return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

        return router

    def middleware(self, service_name: str):
        metrics = self

        class MetricsMiddleware(BaseHTTPMiddleware):
            async def dispatch(self, request: Request, call_next):  # type: ignore[override]
                start = time.perf_counter()
                status_code = 500
                try:
                    response = await call_next(request)
                    status_code = response.status_code
                    return response
                finally:
                    if not request.scope.get("_observability_http_recorded"):
                        request.scope["_observability_http_recorded"] = True
                        duration = time.perf_counter() - start
                        route = request.scope.get("route")
                        path = getattr(route, "path", request.url.path)
                        metrics.observe_request(
                            method=request.method,
                            path=path,
                            status_code=status_code,
                            duration=duration,
                            service=service_name,
                        )

        return MetricsMiddleware
