import json
from pathlib import Path
from typing import Dict, Optional

from src.entity.artifact_entity import ModelRegistryArtifact
from src.entity.config_entity import ModelRegistryConfig
from ..mlflow import get_mlflow_client, log_metrics, log_params, setup_mlflow
from ...platform.observability.logging_config import get_logger
from ...platform.observability.tracing import trace_function

logger = get_logger(__name__)


class ModelRegistry:
    def __init__(self, config: ModelRegistryConfig):
        self.config = config
        self.root_dir = self.config.resolve_dir()
        self.registry_result_path = self.root_dir / "registry_result.json"

    @staticmethod
    def _load_json(path: str) -> Dict:
        path_obj = Path(path)
        if not path_obj.exists():
            return {}
        with path_obj.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _resolve_trainer_run_info(self) -> Dict[str, Optional[str]]:
        trainer_run_id = self.config.trainer_run_id
        logged_model_artifact_path = self.config.logged_model_artifact_path

        if not trainer_run_id and self.config.trainer_run_info_path:
            payload = self._load_json(self.config.trainer_run_info_path)
            trainer_run_id = payload.get("trainer_run_id")
            logged_model_artifact_path = payload.get("logged_model_artifact_path")

        return {
            "trainer_run_id": trainer_run_id,
            "logged_model_artifact_path": logged_model_artifact_path,
        }

    def _load_quality_gate(self) -> Optional[Dict]:
        if not self.config.quality_gate_path:
            return None
        payload = self._load_json(self.config.quality_gate_path)
        return payload if payload else None

    @trace_function("run_model_registry", attributes={"component": "model_registry"})
    def initiate_model_registry(self) -> ModelRegistryArtifact:
        quality_gate = self._load_quality_gate()
        gate_passed = bool(quality_gate.get("passed", False)) if quality_gate else False
        target_stage = self.config.target_stage_on_pass if gate_passed else self.config.target_stage_on_fail
        shadow_mode = bool(self.config.shadow_mode)
        if shadow_mode:
            target_stage = None

        if self.config.fail_on_gate and not gate_passed and not shadow_mode:
            message = "Quality gate failed; skipping registry update."
            logger.error("registry_blocked", reason=message)
            result = {
                "status": "skipped",
                "reason": message,
                "quality_gate": quality_gate,
            }
            with self.registry_result_path.open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            raise RuntimeError(message)

        mlflow = None
        if self.config.enable_mlflow:
            mlflow = setup_mlflow(
                tracking_uri=self.config.mlflow_tracking_uri,
                experiment_name=self.config.mlflow_experiment_name,
                tags=self.config.mlflow_tags,
            )
        if mlflow is None:
            raise RuntimeError("MLflow is not available for model registry.")

        active_run = mlflow.active_run()
        if active_run is None:
            run = mlflow.start_run(run_name=self.config.mlflow_run_name or "model-registry")
        else:
            run = mlflow.start_run(run_name=self.config.mlflow_run_name or "model-registry", nested=True)

        model_version = None
        if shadow_mode:
            deployment_alias = self.config.alias_on_shadow
        else:
            deployment_alias = self.config.alias_on_pass if gate_passed else self.config.alias_on_fail
        stage_transitioned = False
        stage_transition_enabled = (
            self.config.enable_stage_transition
            or self.config.registry_strategy.lower() == "stage_and_alias"
        )
        auto_promoted = False
        try:
            eval_metrics = self._load_json(self.config.evaluation_metrics_path)
            log_params(
                mlflow,
                {
                    "model_name": self.config.model_name,
                    "model_checkpoint_path": self.config.model_checkpoint_path,
                    "target_stage": target_stage,
                    "quality_gate_passed": gate_passed,
                    "registry_strategy": self.config.registry_strategy,
                    "deployment_alias": deployment_alias,
                    "shadow_mode": shadow_mode,
                },
            )
            if eval_metrics:
                metrics_payload = eval_metrics.get("metrics", eval_metrics)
                log_metrics(
                    mlflow,
                    {
                        "accuracy": metrics_payload.get("accuracy", 0.0),
                        "macro_f1": metrics_payload.get("macro_f1", 0.0),
                        "macro_recall": metrics_payload.get("macro_recall", 0.0),
                        "auc": metrics_payload.get("auc", 0.0) or 0.0,
                    },
                )
                if gate_passed and self.config.auto_promote_enabled and not shadow_mode:
                    accuracy = float(metrics_payload.get("accuracy", 0.0) or 0.0)
                    macro_f1 = float(metrics_payload.get("macro_f1", 0.0) or 0.0)
                    macro_recall = float(metrics_payload.get("macro_recall", 0.0) or 0.0)
                    auc = float(metrics_payload.get("auc", 0.0) or 0.0)
                    meets_thresholds = (
                        accuracy >= self.config.auto_promote_min_accuracy
                        and macro_f1 >= self.config.auto_promote_min_macro_f1
                        and macro_recall >= self.config.auto_promote_min_macro_recall
                        and auc >= self.config.auto_promote_min_auc
                    )
                    if meets_thresholds:
                        deployment_alias = self.config.alias_on_pass
                        auto_promoted = True
                    else:
                        deployment_alias = self.config.alias_on_fail

            run_info = self._resolve_trainer_run_info()
            trainer_run_id = run_info.get("trainer_run_id")
            logged_model_artifact_path = run_info.get("logged_model_artifact_path") or "model"
            if not trainer_run_id:
                raise RuntimeError(
                    "trainer_run_id is required to register from training run. "
                    "Set model_registry.trainer_run_id or trainer_run_info_path."
                )

            model_uri = f"runs:/{trainer_run_id}/{logged_model_artifact_path}"

            client = get_mlflow_client(mlflow)
            if client is None:
                raise RuntimeError("MLflow client is not available for registry operations.")

            registered = client.register_model(model_uri, self.config.model_name)
            model_version = str(registered.version)

            client.set_registered_model_alias(
                self.config.model_name,
                deployment_alias,
                registered.version,
            )

            if stage_transition_enabled and target_stage:
                client.transition_model_version_stage(
                    name=self.config.model_name,
                    version=registered.version,
                    stage=target_stage,
                    archive_existing_versions=self.config.archive_existing_versions,
                )
                stage_transitioned = True

            if self.config.model_description:
                client.update_registered_model(
                    name=self.config.model_name,
                    description=self.config.model_description,
                )

            for key, value in self.config.model_version_tags.items():
                client.set_model_version_tag(self.config.model_name, registered.version, key, value)

            log_params(
                mlflow,
                {
                    "registered_version": model_version,
                    "deployment_alias": deployment_alias,
                    "stage_transitioned": stage_transitioned,
                    "auto_promoted": auto_promoted,
                },
            )

            result = {
                "status": "registered",
                "model_name": self.config.model_name,
                "model_version": model_version,
                "target_stage": target_stage,
                "deployment_alias": deployment_alias,
                "registry_strategy": self.config.registry_strategy,
                "shadow_mode": shadow_mode,
                "stage_transitioned": stage_transitioned,
                "auto_promoted": auto_promoted,
                "quality_gate": quality_gate,
            }
        finally:
            mlflow.end_run()

        with self.registry_result_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        return ModelRegistryArtifact(
            registry_result_path=str(self.registry_result_path),
            model_name=self.config.model_name,
            model_version=model_version,
            target_stage=target_stage,
            deployment_alias=deployment_alias,
            message="Model registry update completed.",
        )
