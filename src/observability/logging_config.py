"""Structured logging with trace/span/request correlation."""

from contextvars import ContextVar
import json
import logging
import sys
from typing import Any, Dict, Optional

import structlog
from opentelemetry import trace
from structlog.stdlib import ProcessorFormatter

from .config import ObservabilitySettings

# Context variables for request-scoped data
_request_id_ctx: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
_service_name_ctx: ContextVar[Optional[str]] = ContextVar("service_name", default=None)


def _current_trace_context() -> Dict[str, Optional[str]]:
    span = trace.get_current_span()
    span_context = span.get_span_context() if span else None
    if span_context and span_context.is_valid:
        return {
            "trace_id": format(span_context.trace_id, "032x"),
            "span_id": format(span_context.span_id, "016x"),
        }
    return {"trace_id": None, "span_id": None}


def _inject_trace_context(logger: Any, method_name: str, event_dict: Dict[str, Any]) -> Dict[str, Any]:
    ctx = _current_trace_context()
    event_dict.setdefault("trace_id", ctx["trace_id"])
    event_dict.setdefault("span_id", ctx["span_id"])
    return event_dict


def _inject_request_context(logger: Any, method_name: str, event_dict: Dict[str, Any]) -> Dict[str, Any]:
    req_id = _request_id_ctx.get()
    if req_id:
        event_dict.setdefault("request_id", req_id)
    service_name = _service_name_ctx.get()
    if service_name:
        event_dict.setdefault("service_name", service_name)
    return event_dict


def _json_renderer(settings: ObservabilitySettings):
    def _render(obj, **kwargs):
        # structlog may pass json.dumps kwargs (e.g., default); preserve caller values.
        options = dict(kwargs)
        options.setdefault("default", str)
        if settings.log_json_indent is not None:
            options.setdefault("indent", settings.log_json_indent)
        return json.dumps(obj, **options)

    return _render


def setup_logging(settings: Optional[ObservabilitySettings] = None):
    """Configure structured JSON logging with OTEL correlation."""

    settings = settings or ObservabilitySettings()
    level = settings.level_as_int()

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)

    pre_chain = [
        structlog.contextvars.merge_contextvars,
        _inject_request_context,
        _inject_trace_context,
        structlog.stdlib.add_log_level,
        timestamper,
    ]

    json_renderer = structlog.processors.JSONRenderer(serializer=_json_renderer(settings))

    formatter = ProcessorFormatter(
        processor=json_renderer,
        foreign_pre_chain=pre_chain,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    logging.basicConfig(level=level, handlers=[handler], force=True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _inject_request_context,
            _inject_trace_context,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            timestamper,
            structlog.processors.dict_tracebacks,
            ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Bind static context
    structlog.contextvars.bind_contextvars(service_name=settings.service_name, environment=settings.environment)
    _service_name_ctx.set(settings.service_name)
    return structlog.get_logger()


def bind_request_context(request_id: Optional[str] = None, **extra: Any):
    if request_id:
        _request_id_ctx.set(request_id)
        structlog.contextvars.bind_contextvars(request_id=request_id)
    if extra:
        structlog.contextvars.bind_contextvars(**extra)


def bind_operation_context(operation: str, **extra: Any):
    """Bind non-request scoped context (e.g., pipeline stage, worker operation)."""

    payload = {"operation": operation}
    if extra:
        payload.update(extra)
    structlog.contextvars.bind_contextvars(**payload)


def clear_request_context():
    # Unbind only keys we own; ignore missing keys.
    try:
        structlog.contextvars.unbind_contextvars("request_id", "operation", "path", "method")
    except Exception:
        pass
    _request_id_ctx.set(None)


def get_logger(name: Optional[str] = None):
    return structlog.get_logger(name) if name else structlog.get_logger()