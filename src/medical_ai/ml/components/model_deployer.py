import json
from pathlib import Path
from typing import Optional

from src.entity.artifact_entity import ModelDeploymentArtifact
from src.entity.config_entity import ModelDeploymentConfig
from ..mlflow import get_mlflow_client, log_params
from ..mlflow.run_lifecycle import managed_run
from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function

logger = get_logger(__name__)


class ModelDeployer:
    def __init__(self, config: ModelDeploymentConfig):
        self.config = config
        self.root_dir = self.config.resolve_dir()
        self.manifest_path = self.root_dir / "deployment_manifest.json"

    def _resolve_model_uri(self, mlflow) -> str:
        client = get_mlflow_client(mlflow)
        if client is None:
            raise RuntimeError("MLflow client unavailable for deployment.")

        if self.config.model_version:
            return f"models:/{self.config.model_name}/{self.config.model_version}"

        if getattr(self.config, "model_alias", None):
            client.get_model_version_by_alias(self.config.model_name, self.config.model_alias)
            return f"models:/{self.config.model_name}@{self.config.model_alias}"

        raise RuntimeError("Either model_version or model_alias must be provided.")

    def _write_fastapi_env(self, model_uri: str) -> Path:
        env_path = self.root_dir / "fastapi.env"
        env_path.write_text(
            "\n".join(
                [
                    f"MODEL_URI={model_uri}",
                    f"MODEL_NAME={self.config.model_name}",
                    f"MODEL_STAGE={self.config.model_stage}",
                    f"SERVICE_PORT={self.config.service_port}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return env_path

    def _write_kserve_manifest(self, model_uri: str) -> Path:
        storage_uri = self.config.kserve_storage_uri or model_uri
        manifest = {
            "apiVersion": "serving.kserve.io/v1beta1",
            "kind": "InferenceService",
            "metadata": {
                "name": self.config.kserve_service_name,
                "namespace": self.config.kserve_namespace,
            },
            "spec": {
                "predictor": {
                    "model": {
                        "modelFormat": {"name": "mlflow"},
                        "storageUri": storage_uri,
                    }
                }
            },
        }
        path = self.root_dir / "kserve_inferenceservice.json"
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return path

    @trace_function("run_model_deployment", attributes={"component": "model_deployer"})
    def initiate_model_deployment(self) -> ModelDeploymentArtifact:
        with managed_run(
            enable_mlflow=True,
            tracking_uri=self.config.mlflow_tracking_uri,
            experiment_name=self.config.mlflow_experiment_name,
            run_name=self.config.mlflow_run_name or "model-deployment",
            tags=self.config.mlflow_tags,
        ) as mlflow:
            if mlflow is None:
                raise RuntimeError("MLflow is not available for deployment.")

            model_uri = self._resolve_model_uri(mlflow)
            log_params(
                mlflow,
                {
                    "target": self.config.target,
                    "model_name": self.config.model_name,
                    "model_stage": self.config.model_stage,
                    "model_alias": self.config.model_alias,
                    "model_uri": model_uri,
                },
            )

            if self.config.target == "fastapi":
                manifest_path = self._write_fastapi_env(model_uri)
            elif self.config.target == "kserve":
                manifest_path = self._write_kserve_manifest(model_uri)
            else:
                raise ValueError("Unsupported deployment target: %s" % self.config.target)

            payload = {
                "target": self.config.target,
                "model_uri": model_uri,
                "manifest_path": str(manifest_path),
            }
            self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return ModelDeploymentArtifact(
            deployment_manifest_path=str(self.manifest_path),
            model_uri=model_uri,
            target=self.config.target,
            message="Deployment manifest generated.",
        )
