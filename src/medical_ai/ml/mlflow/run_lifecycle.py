from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Optional

from ...platform.observability.logging_config import get_logger
from . import setup_mlflow

logger = get_logger(__name__)


@contextmanager
def managed_run(
    *,
    enable_mlflow: bool,
    tracking_uri: Optional[str],
    experiment_name: Optional[str],
    run_name: Optional[str],
    tags: Optional[Dict[str, str]] = None,
):
    """Shared helper for MLflow run lifecycle with nested-run safety."""

    mlflow = None
    started = False
    if enable_mlflow:
        mlflow = setup_mlflow(tracking_uri=tracking_uri, experiment_name=experiment_name, tags=tags)

    try:
        if mlflow is not None:
            active = mlflow.active_run()
            if active is None:
                mlflow.start_run(run_name=run_name)
            else:
                mlflow.start_run(run_name=run_name, nested=True)
            started = True
        yield mlflow
    finally:
        if mlflow is not None and started:
            try:
                mlflow.end_run()
            except Exception as exc:  # noqa: BLE001
                logger.warning("mlflow_end_run_failed", error=str(exc))
