"""Prometheus metrics helpers and FastAPI middleware."""

import time
from typing import Optional

from fastapi import APIRouter, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request


class ObservabilityMetrics:
    _instances = {}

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
            ["model_name", "status", "service"],
            namespace=namespace,
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
        )
        self.inference_counter = Counter(
            "ml_inference_total",
            "Total model inference calls",
            ["model_name", "status", "service"],
            namespace=namespace,
        )

    def observe_request(self, method: str, path: str, status_code: int, duration: float, service: str):
        status = str(status_code)
        self.request_counter.labels(method=method, path=path, status=status, service=service).inc()
        self.request_latency.labels(method=method, path=path, service=service).observe(duration)
        if int(status_code) >= 400:
            self.request_errors.labels(method=method, path=path, status=status, service=service).inc()

    def record_inference(self, model_name: str, duration: float, service: str, success: bool = True):
        status = "success" if success else "failure"
        self.inference_latency.labels(model_name=model_name, status=status, service=service).observe(duration)
        self.inference_counter.labels(model_name=model_name, status=status, service=service).inc()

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
                    if request.scope.get("_observability_http_recorded"):
                        return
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