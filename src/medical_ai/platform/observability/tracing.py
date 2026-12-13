"""OpenTelemetry tracing with OTLP export and decorators for manual spans."""

import inspect
import logging
import socket
from collections.abc import Callable
from functools import wraps
from typing import Any
from urllib.parse import urlparse

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.logging import LoggingInstrumentor
from opentelemetry.instrumentation.requests import RequestsInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Status, StatusCode

from .config import ObservabilitySettings

logger = logging.getLogger(__name__)
_settings = ObservabilitySettings()
_requests_instrumented = False
_logging_instrumented = False
_fastapi_instrumented_ids = set()


def _is_local_otlp_endpoint(endpoint: str) -> bool:
    parsed = urlparse(endpoint)
    host = (parsed.hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _is_endpoint_reachable(endpoint: str, timeout_seconds: float = 0.3) -> bool:
    parsed = urlparse(endpoint)
    host = parsed.hostname
    if not host:
        return False

    default_port = 443 if parsed.scheme == "https" else 80
    port = parsed.port or default_port
    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True
    except OSError:
        return False


def init_tracer(settings: ObservabilitySettings | None = None) -> TracerProvider:
    """Configure OTEL tracer with OTLP exporter and sane fallbacks."""

    global _settings
    _settings = settings or ObservabilitySettings()

    resource = Resource.create(
        {
            "service.name": _settings.service_name,
            "deployment.environment": _settings.environment,
        }
    )

    provider = TracerProvider(
        resource=resource,
        sampler=ParentBased(TraceIdRatioBased(_settings.trace_sample_ratio)),
    )

    if not _settings.tracing_enabled:
        trace.set_tracer_provider(provider)
        logger.info("Tracing disabled by configuration")
        return provider

    try:
        # In local development, skip OTLP export if no collector is listening.
        if _is_local_otlp_endpoint(_settings.otlp_endpoint) and not _is_endpoint_reachable(_settings.otlp_endpoint):
            logger.info(
                "Local OTLP collector is not reachable at %s; running tracing without remote export",
                _settings.otlp_endpoint,
            )
        else:
            exporter = OTLPSpanExporter(
                endpoint=_settings.otlp_endpoint,
                insecure=_settings.otlp_insecure,
            )
            provider.add_span_processor(BatchSpanProcessor(exporter))
    except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
        logger.warning("OTLP exporter unavailable, falling back to console exporter: %s", exc)
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)

    # Auto-instrument common libraries
    global _logging_instrumented
    global _requests_instrumented

    if not _logging_instrumented:
        LoggingInstrumentor().instrument(set_logging_format=False)
        _logging_instrumented = True
    if not _requests_instrumented:
        RequestsInstrumentor().instrument()
        _requests_instrumented = True

    return provider


def instrument_fastapi_app(app, tracer_provider: TracerProvider | None = None, settings: ObservabilitySettings | None = None):
    """Attach FastAPI instrumentation and propagate settings."""

    settings = settings or _settings or ObservabilitySettings()
    provider = tracer_provider or trace.get_tracer_provider()
    try:
        app_id = id(app)
        if app_id in _fastapi_instrumented_ids:
            return
        FastAPIInstrumentor.instrument_app(
            app,
            tracer_provider=provider,
            excluded_urls=settings.metrics_path,
        )
        _fastapi_instrumented_ids.add(app_id)
    except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
        logger.warning("Failed to instrument FastAPI app: %s", exc)


def trace_function(span_name: str | None = None, attributes: dict[str, Any] | None = None):
    """Decorator for manual tracing of sync/async functions."""

    attributes = attributes or {}

    def decorator(fn: Callable):
        name = span_name or fn.__name__

        if inspect.iscoroutinefunction(fn):
            @wraps(fn)
            async def async_wrapper(*args, **kwargs):
                tracer = trace.get_tracer(_settings.service_name)
                with tracer.start_as_current_span(name) as span:
                    for key, value in attributes.items():
                        span.set_attribute(key, value)
                    try:
                        result = await fn(*args, **kwargs)
                        return result
                    except Exception as exc:
                        span.record_exception(exc)
                        span.set_status(Status(StatusCode.ERROR, str(exc)))
                        raise

            return async_wrapper

        @wraps(fn)
        def sync_wrapper(*args, **kwargs):
            tracer = trace.get_tracer(_settings.service_name)
            with tracer.start_as_current_span(name) as span:
                for key, value in attributes.items():
                    span.set_attribute(key, value)
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:
                    span.record_exception(exc)
                    span.set_status(Status(StatusCode.ERROR, str(exc)))
                    raise

        return sync_wrapper

    return decorator