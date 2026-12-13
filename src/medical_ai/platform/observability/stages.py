from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from medical_ai.platform.observability.config import ObservabilitySettings
from medical_ai.platform.observability.logging_config import get_logger
from medical_ai.platform.observability.metrics import ObservabilityMetrics


@dataclass(slots=True)
class StageObserver:
    """Facade to standardize logging and metrics calls per stage."""

    stage: str
    _logger: Any = field(init=False, repr=False)
    _settings: ObservabilitySettings = field(init=False, repr=False)
    _metrics: ObservabilityMetrics = field(init=False, repr=False)

    def __post_init__(self) -> None:
        settings = ObservabilitySettings()
        self._logger = get_logger(self.stage)
        self._settings = settings
        self._metrics = ObservabilityMetrics(namespace=settings.service_name.replace("-", "_"))

    def stage_start(self, **fields) -> float:
        self._logger.info("stage_started", stage=self.stage, **fields)
        return perf_counter()

    def stage_success(self, started_at: float, **fields) -> None:
        elapsed_ms = (perf_counter() - started_at) * 1000.0
        self._logger.info("stage_completed", stage=self.stage, duration_ms=elapsed_ms, **fields)

    def stage_failure(self, started_at: float | None, error: Exception, **fields) -> None:
        duration_ms = None
        if started_at is not None:
            duration_ms = (perf_counter() - started_at) * 1000.0
        self._logger.exception(
            "stage_failed",
            stage=self.stage,
            duration_ms=duration_ms,
            error=str(error),
            **fields,
        )

    def model_perf(self, model_name: str, model_alias: str, metrics: dict[str, float]) -> None:
        self._metrics.set_model_performance(
            model_name=model_name,
            model_alias=model_alias,
            service=self._settings.service_name,
            accuracy=metrics.get("accuracy"),
            macro_f1=metrics.get("macro_f1"),
            macro_recall=metrics.get("macro_recall"),
            topk_accuracy=metrics.get("topk_accuracy"),
        )
        self._metrics.push_metrics(
            self._settings.metrics_pushgateway_url,
            job=self._settings.metrics_pushgateway_job,
            instance=self._settings.metrics_pushgateway_instance,
        )
