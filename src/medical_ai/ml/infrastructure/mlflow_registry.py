from __future__ import annotations

from medical_ai.ml.domain.models import ModelIdentity
from medical_ai.ml.domain.ports import ModelResolverPort


class MlflowModelResolver(ModelResolverPort):
    """The canonical resolver for registry aliases and serving audit metadata."""

    def __init__(self, *, tracking_uri: str | None = None) -> None:
        self._tracking_uri = tracking_uri

    def resolve(self, *, model_uri: str | None, model_name: str, model_alias: str | None) -> ModelIdentity:
        if model_uri:
            return ModelIdentity(name=model_name, uri=model_uri, alias=model_alias)
        if not model_alias:
            raise RuntimeError("MODEL_ALIAS or MODEL_URI must be configured")
        uri = f"models:/{model_name}@{model_alias}"
        try:
            from mlflow.tracking import MlflowClient

            client = MlflowClient(tracking_uri=self._tracking_uri)
            version = client.get_model_version_by_alias(model_name, model_alias)
            return ModelIdentity(name=model_name, uri=uri, version=str(version.version), alias=model_alias)
        except Exception as exc:
            raise RuntimeError(f"Unable to resolve MLflow model alias '{model_name}@{model_alias}'") from exc
