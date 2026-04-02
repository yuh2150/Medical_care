import os
from typing import Optional

from observability.logging_config import get_logger

logger = get_logger(__name__)


def _setup_mlflow_tracking(tracking_uri: Optional[str]) -> None:
    if tracking_uri:
        os.environ["MLFLOW_TRACKING_URI"] = tracking_uri


def set_model_alias(
    *,
    model_name: str,
    model_version: str,
    alias: str,
    tracking_uri: Optional[str] = None,
) -> None:
    _setup_mlflow_tracking(tracking_uri)
    import mlflow
    from mlflow.tracking import MlflowClient

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    client.set_registered_model_alias(model_name, alias, model_version)
    logger.info("model_alias_set", model_name=model_name, alias=alias, version=model_version)


def transition_model_stage(
    *,
    model_name: str,
    model_version: str,
    stage: str,
    archive_existing_versions: bool = True,
    tracking_uri: Optional[str] = None,
) -> None:
    _setup_mlflow_tracking(tracking_uri)
    import mlflow
    from mlflow.tracking import MlflowClient

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=model_version,
        stage=stage,
        archive_existing_versions=archive_existing_versions,
    )
    logger.info(
        "model_stage_transitioned",
        model_name=model_name,
        version=model_version,
        stage=stage,
        archive_existing_versions=archive_existing_versions,
    )
