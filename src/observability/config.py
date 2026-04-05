import os
from dataclasses import dataclass, field
from typing import Optional


def _str_to_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(name, default)


def _env_first(*names: str, default: Optional[str] = None) -> Optional[str]:
    for name in names:
        value = os.getenv(name)
        if value is not None and value != "":
            return value
    return default


def _safe_float(value: Optional[str], default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(max_value, value))


@dataclass
class ObservabilitySettings:
    """Environment-driven settings for observability components."""

    service_name: str = field(default_factory=lambda: _env_first("SERVICE_NAME", default="medical-care-service") or "medical-care-service")
    environment: str = field(default_factory=lambda: _env_first("ENVIRONMENT", "APP_ENV", default="local") or "local")

    tracing_enabled: bool = field(default_factory=lambda: _str_to_bool(_env_first("OTEL_TRACING_ENABLED"), True))
    trace_sample_ratio: float = field(default_factory=lambda: _clamp(_safe_float(_env_first("OTEL_TRACE_SAMPLE_RATIO"), 1.0), 0.0, 1.0))
    otlp_endpoint: str = field(default_factory=lambda: _env_first("OTEL_EXPORTER_OTLP_ENDPOINT", default="http://localhost:4317") or "http://localhost:4317")
    otlp_insecure: bool = field(default_factory=lambda: _str_to_bool(_env("OTEL_EXPORTER_OTLP_INSECURE"), True))

    metrics_enabled: bool = field(default_factory=lambda: _str_to_bool(_env_first("METRICS_ENABLED"), True))
    metrics_path: str = field(default_factory=lambda: _env_first("METRICS_PATH", default="/metrics") or "/metrics")
    metrics_pushgateway_url: Optional[str] = field(default_factory=lambda: _env("PROMETHEUS_PUSHGATEWAY_URL"))
    metrics_pushgateway_job: str = field(
        default_factory=lambda: _env("PROMETHEUS_PUSHGATEWAY_JOB", _env("SERVICE_NAME", "medical-care-service"))
    )
    metrics_pushgateway_instance: Optional[str] = field(default_factory=lambda: _env("PROMETHEUS_PUSHGATEWAY_INSTANCE"))

    log_level: str = field(default_factory=lambda: _env_first("LOG_LEVEL", "APP_LOG_LEVEL", default="INFO") or "INFO")
    log_json_indent: Optional[int] = field(default_factory=lambda: None)

    request_id_header: str = field(default_factory=lambda: _env("REQUEST_ID_HEADER", "X-Request-ID"))

    def level_as_int(self) -> int:
        import logging

        level_name = self.log_level.upper()
        return getattr(logging, level_name, logging.INFO)
