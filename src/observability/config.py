import os
from dataclasses import dataclass, field
from typing import Optional


def _str_to_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.getenv(name, default)


@dataclass
class ObservabilitySettings:
    """Environment-driven settings for observability components."""

    service_name: str = field(default_factory=lambda: _env("SERVICE_NAME", "medical-care-service"))
    environment: str = field(default_factory=lambda: _env("ENVIRONMENT", "local"))

    tracing_enabled: bool = field(default_factory=lambda: _str_to_bool(_env("OTEL_TRACING_ENABLED"), True))
    trace_sample_ratio: float = field(default_factory=lambda: float(_env("OTEL_TRACE_SAMPLE_RATIO", "1.0")))
    otlp_endpoint: str = field(default_factory=lambda: _env("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317"))
    otlp_insecure: bool = field(default_factory=lambda: _str_to_bool(_env("OTEL_EXPORTER_OTLP_INSECURE"), True))

    metrics_enabled: bool = field(default_factory=lambda: _str_to_bool(_env("METRICS_ENABLED"), True))
    metrics_path: str = field(default_factory=lambda: _env("METRICS_PATH", "/metrics"))
    metrics_pushgateway_url: Optional[str] = field(default_factory=lambda: _env("PROMETHEUS_PUSHGATEWAY_URL"))
    metrics_pushgateway_job: str = field(
        default_factory=lambda: _env("PROMETHEUS_PUSHGATEWAY_JOB", _env("SERVICE_NAME", "medical-care-service"))
    )
    metrics_pushgateway_instance: Optional[str] = field(default_factory=lambda: _env("PROMETHEUS_PUSHGATEWAY_INSTANCE"))

    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    log_json_indent: Optional[int] = field(default_factory=lambda: None)

    request_id_header: str = field(default_factory=lambda: _env("REQUEST_ID_HEADER", "X-Request-ID"))

    def level_as_int(self) -> int:
        import logging

        level_name = self.log_level.upper()
        return getattr(logging, level_name, logging.INFO)
