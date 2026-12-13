"""Helpers for interacting with MLflow tracking and model registry."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ...platform.observability.logging_config import get_logger

logger = get_logger(__name__)


def _try_import_mlflow():
	try:
		import mlflow  # type: ignore

		return mlflow
	except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
		logger.warning("mlflow_import_failed", error=str(exc))
		return None


def setup_mlflow(
	*,
	tracking_uri: str | None,
	experiment_name: str | None,
	tags: dict[str, str] | None = None,
):
	mlflow = _try_import_mlflow()
	if mlflow is None:
		return None

	if tracking_uri:
		mlflow.set_tracking_uri(tracking_uri)
	if experiment_name:
		mlflow.set_experiment(experiment_name)
	if tags:
		mlflow.set_tags(tags)
	return mlflow


def log_params(mlflow, params: dict[str, Any]):
	if not mlflow:
		return
	safe_params = {k: v for k, v in params.items() if v is not None}
	mlflow.log_params(safe_params)


def log_metrics(mlflow, metrics: dict[str, float], step: int | None = None):
	if not mlflow:
		return
	mlflow.log_metrics(metrics, step=step)


def log_artifacts(mlflow, paths: Iterable[str]):
	if not mlflow:
		return
	for path in paths:
		try:
			mlflow.log_artifact(path)
		except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
			logger.warning("mlflow_log_artifact_failed", path=path, error=str(exc))


def get_mlflow_client(mlflow):
	if not mlflow:
		return None
	try:
		from mlflow.tracking import MlflowClient  # type: ignore

		return MlflowClient()
	except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
		logger.warning("mlflow_client_unavailable", error=str(exc))
		return None


from .run_lifecycle import managed_run as managed_run
