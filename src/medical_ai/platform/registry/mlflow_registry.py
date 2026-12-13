from __future__ import annotations

from medical_ai.core.errors import DomainError, ErrorCode
from medical_ai.ml.mlflow import get_mlflow_client, setup_mlflow

from .model_registry import ModelRegistryAdapter


class MlflowRegistryAdapter(ModelRegistryAdapter):
    def __init__(self, tracking_uri: str | None = None):
        mlflow = setup_mlflow(tracking_uri=tracking_uri, experiment_name=None, tags=None)
        if mlflow is None:
            raise DomainError("MLflow is unavailable", code=ErrorCode.MODEL_REGISTRY_ERROR)
        client = get_mlflow_client(mlflow)
        if client is None:
            raise DomainError("MLflow client unavailable", code=ErrorCode.MODEL_REGISTRY_ERROR)
        self.client = client

    def register(self, model_name: str, model_uri: str) -> str:
        registered = self.client.register_model(model_uri, model_name)
        return str(registered.version)

    def set_alias(self, model_name: str, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(model_name, alias, version)

    def transition_stage(self, model_name: str, version: str, stage: str, archive_existing_versions: bool = True) -> None:
        self.client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=stage,
            archive_existing_versions=archive_existing_versions,
        )
