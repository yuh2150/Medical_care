from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from box import ConfigBox

from medical_ai.core.errors import ConfigError
from medical_ai.core.settings import RuntimeSettings
from medical_ai.ml.config.artifacts import get_local_artifacts_root, rewrite_artifacts_paths
from medical_ai.ml.config.entities import (
    DataDriftConfig,
    DataIngestionConfig,
    DataLineageConfig,
    DataSchemaEnforcementConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelDeploymentConfig,
    ModelEvaluationConfig,
    ModelPackagingConfig,
    ModelPredictionConfig,
    ModelRegistryConfig,
    ModelTrainerConfig,
)
from medical_ai.ml.config.paths import CONFIG_FILE_PATH, PARAMS_FILE_PATH
from medical_ai.ml.utils import create_directories, read_yaml

from .acceptance import load_acceptance
from .pipeline_config import PipelineConfig


def _as_tuple(value: Iterable[Any]) -> tuple[Any, ...]:
    return tuple(value) if value is not None else ()


def _as_dict(value: Any) -> dict[str, Any]:
    return dict(value) if value is not None else {}


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = _deep_merge(merged.get(key), value)
        return merged
    return override if override is not None else base


def _load_manifest_config(config_filepath: Path, *, env_name: str) -> dict[str, Any]:
    """Load configs/config.yaml manifest and return merged config dict.

    The manifest format:
    - `includes`: list of yaml files relative to the manifest directory.
    - env overrides are auto-loaded from `env/{APP_ENV}.yaml` if present.
    """

    manifest_path = Path(config_filepath)
    manifest_dir = manifest_path.parent
    manifest = _load_yaml_dict(manifest_path)
    includes = manifest.get("includes") or []

    merged: dict[str, Any] = {}
    for rel in includes:
        rel_path = Path(str(rel))
        cfg = _load_yaml_dict(manifest_dir / rel_path)
        merged = _deep_merge(merged, cfg)

    env_override_path = manifest_dir / "env" / f"{env_name}.yaml"
    env_override = _load_yaml_dict(env_override_path)
    merged = _deep_merge(merged, env_override)
    return merged


class ConfigurationManager:
    def __init__(
        self,
        config_filepath: Path = CONFIG_FILE_PATH,
        params_filepath: Path = PARAMS_FILE_PATH,
    ):
        self.runtime_settings = RuntimeSettings.from_env()
        self.runtime_settings.validate_or_raise()
        env_name = self.runtime_settings.app_env.lower()

        # config.yaml is a manifest (includes + env overrides)
        raw_config_dict = _load_manifest_config(config_filepath, env_name=env_name)
        try:
            self.typed_pipeline_config = PipelineConfig.from_dict(raw_config_dict)
        except Exception as exc:
            raise ConfigError(f"Invalid pipeline configuration: {exc}") from exc

        # params.yaml stays a single file (env overrides can be provided under configs/env/{env}.yaml
        # as `params: {...}` if needed later)
        raw_params = read_yaml(params_filepath)

        self.artifacts_local_root = get_local_artifacts_root()
        rewritten = rewrite_artifacts_paths(raw_config_dict, local_root=self.artifacts_local_root)
        self.config = ConfigBox(rewritten)

        # Allow env overrides to supply params under `params:` in the env yaml
        env_params = raw_config_dict.get("params") if isinstance(raw_config_dict, dict) else None
        if env_params:
            base_params_dict = dict(raw_params) if isinstance(raw_params, dict) else {}
            merged_params = _deep_merge(base_params_dict, env_params)
            self.params = ConfigBox(merged_params)
        else:
            self.params = raw_params

        create_directories([str(self.artifacts_local_root)])

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        config = self.config.data_ingestion
        create_directories([config.root_dir, config.unzip_dir])

        return DataIngestionConfig(
            root_dir=config.root_dir,
            dataset_name=config.dataset_name,
            local_data_file=config.local_data_file,
            unzip_dir=config.unzip_dir,
            status_file=config.status_file,
            enable_mlflow=config.enable_mlflow,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        config = self.config.data_validation
        create_directories([config.root_dir])

        return DataValidationConfig(
            root_dir=config.root_dir,
            report_file=config.report_file,
            required_columns=_as_tuple(config.required_columns),
            image_extensions=_as_tuple(config.image_extensions),
            enable_mlflow=config.enable_mlflow,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        config = self.config.data_transformation
        create_directories([config.root_dir])

        return DataTransformationConfig(
            root_dir=config.root_dir,
            processed_image_size=_as_tuple(config.processed_image_size),
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            random_seed=config.random_seed,
            enable_mlflow=config.enable_mlflow,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        config = self.config.model_trainer
        params = self.params.trainer
        create_directories([config.root_dir])

        return ModelTrainerConfig(
            root_dir=config.root_dir,
            transforms_config_path=config.transforms_config_path,
            model_name=config.model_name,
            pretrained_model_name=config.pretrained_model_name,
            pretrained=config.pretrained,
            image_size=_as_tuple(config.image_size),
            num_classes=config.num_classes,
            batch_size=params.batch_size,
            num_epochs=params.num_epochs,
            learning_rate=params.learning_rate,
            weight_decay=params.weight_decay,
            warmup_epochs=params.warmup_epochs,
            scheduler=params.scheduler,
            step_size=params.step_size,
            step_gamma=params.step_gamma,
            label_smoothing=params.label_smoothing,
            num_workers=params.num_workers,
            pin_memory=params.pin_memory,
            seed=params.seed,
            amp_enabled=params.amp_enabled,
            gradient_clip_norm=params.gradient_clip_norm,
            early_stopping_patience=params.early_stopping_patience,
            use_weighted_sampler=params.use_weighted_sampler,
            use_class_weights=params.use_class_weights,
            log_every_n_steps=params.log_every_n_steps,
            deterministic=params.deterministic,
            enable_mlflow=config.enable_mlflow,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
            mlflow_log_models=config.mlflow_log_models,
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        config = self.config.model_evaluation
        acceptance, acceptance_sha256 = load_acceptance()
        create_directories([config.root_dir])

        return ModelEvaluationConfig(
            root_dir=config.root_dir,
            transforms_config_path=config.transforms_config_path,
            model_checkpoint_path=config.model_checkpoint_path,
            pretrained_model_name=config.pretrained_model_name,
            production_model_path=config.production_model_path,
            reference_manifest_path=config.reference_manifest_path,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            seed=config.seed,
            calibration_bins=config.calibration_bins,
            latency_warmup_batches=config.latency_warmup_batches,
            latency_num_batches=config.latency_num_batches,
            min_accuracy=acceptance["min_accuracy"],
            min_macro_f1=acceptance["min_macro_f1"],
            min_macro_recall=acceptance["min_macro_recall"],
            min_auc=acceptance["min_auc"],
            max_ece=acceptance["max_ece"],
            max_latency_ms=acceptance["max_latency_ms"],
            latency_tolerance_ms=0.0,
            thresholds_sha256=acceptance_sha256,
            max_allowed_regression=config.max_allowed_regression,
            enable_mlflow=config.enable_mlflow,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )

    def get_model_registry_config(self) -> ModelRegistryConfig:
        config = self.config.model_registry
        create_directories([config.root_dir])

        return ModelRegistryConfig(
            root_dir=config.root_dir,
            model_name=config.model_name,
            model_checkpoint_path=config.model_checkpoint_path,
            transforms_config_path=config.transforms_config_path,
            evaluation_metrics_path=config.evaluation_metrics_path,
            quality_gate_path=config.quality_gate_path,
            num_classes=config.num_classes,
            target_stage_on_pass=config.target_stage_on_pass,
            target_stage_on_fail=config.target_stage_on_fail,
            archive_existing_versions=config.archive_existing_versions,
            fail_on_gate=config.fail_on_gate,
            registry_strategy=getattr(config, "registry_strategy", "alias_only"),
            alias_on_pass=getattr(config, "alias_on_pass", "champion"),
            alias_on_fail=getattr(config, "alias_on_fail", "candidate"),
            alias_on_shadow=getattr(config, "alias_on_shadow", "shadow"),
            shadow_mode=bool(getattr(config, "shadow_mode", False)),
            enable_stage_transition=bool(getattr(config, "enable_stage_transition", False)),
            auto_promote_enabled=bool(getattr(config, "auto_promote_enabled", False)),
            auto_promote_min_accuracy=float(getattr(config, "auto_promote_min_accuracy", 0.0)),
            auto_promote_min_macro_f1=float(getattr(config, "auto_promote_min_macro_f1", 0.0)),
            auto_promote_min_macro_recall=float(getattr(config, "auto_promote_min_macro_recall", 0.0)),
            auto_promote_min_auc=float(getattr(config, "auto_promote_min_auc", 0.0)),
            enable_mlflow=config.enable_mlflow,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
            model_version_tags=_as_dict(config.model_version_tags),
            model_description=config.model_description,
            trainer_run_id=config.trainer_run_id,
            logged_model_artifact_path=config.logged_model_artifact_path,
            trainer_run_info_path=config.trainer_run_info_path,
        )

    def get_model_packaging_config(self) -> ModelPackagingConfig:
        config = self.config.model_packaging
        create_directories([config.root_dir])

        return ModelPackagingConfig(
            root_dir=config.root_dir,
            model_name=config.model_name,
            model_checkpoint_path=config.model_checkpoint_path,
            transforms_config_path=config.transforms_config_path,
            pretrained_model_name=config.pretrained_model_name,
            num_classes=config.num_classes,
            export_torchscript=config.export_torchscript,
            export_onnx=config.export_onnx,
            onnx_opset=config.onnx_opset,
            export_mlflow_pyfunc=config.export_mlflow_pyfunc,
            export_bentoml=config.export_bentoml,
            enable_mlflow=config.enable_mlflow,
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        config = self.config.model_deployment
        create_directories([config.root_dir])

        return ModelDeploymentConfig(
            root_dir=config.root_dir,
            target=config.target,
            environment=config.environment,
            model_name=config.model_name,
            model_stage=config.model_stage,
            model_version=config.model_version,
            model_alias=getattr(config, "model_alias", None),
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
            image_name=config.image_name,
            image_tag=config.image_tag,
            service_port=config.service_port,
            kserve_namespace=config.kserve_namespace,
            kserve_service_name=config.kserve_service_name,
            kserve_storage_uri=config.kserve_storage_uri,
        )

    def get_model_prediction_config(self) -> ModelPredictionConfig:
        config = self.config.model_prediction
        create_directories([config.root_dir, config.input_dir])

        default_drift_report = str(self.artifacts_local_root / "drift/prediction_drift.json")

        return ModelPredictionConfig(
            root_dir=config.root_dir,
            input_dir=config.input_dir,
            output_csv=config.output_csv,
            model_checkpoint_path=config.model_checkpoint_path,
            transforms_config_path=config.transforms_config_path,
            pretrained_model_name=config.pretrained_model_name,
            num_classes=config.num_classes,
            top_k=config.top_k,
            batch_size=config.batch_size,
            device=config.device,
            include_probs=bool(config.include_probs),
            image_extensions=_as_tuple(config.image_extensions),
            reference_predictions_path=getattr(config, "reference_predictions_path", None),
            prediction_drift_report_json=getattr(
                config, "prediction_drift_report_json", default_drift_report
            ),
            prediction_drift_method=getattr(config, "prediction_drift_method", "psi"),
            prediction_drift_threshold=float(getattr(config, "prediction_drift_threshold", 0.2)),
        )

    def get_schema_enforcement_config(self) -> DataSchemaEnforcementConfig:
        config = self.config.schema_enforcement
        create_directories([Path(config.report_path).parent])

        return DataSchemaEnforcementConfig(
            input_metadata_path=config.input_metadata_path,
            report_path=config.report_path,
            required_columns=_as_tuple(config.required_columns),
            allowed_labels=_as_tuple(config.allowed_labels),
            allowed_sex=_as_tuple(config.allowed_sex),
            age_min=config.age_min,
            age_max=config.age_max,
            strict=bool(config.strict),
            enable_mlflow=bool(config.enable_mlflow),
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )

    def get_data_drift_config(self) -> DataDriftConfig:
        config = self.config.data_drift
        create_directories([config.report_dir])

        return DataDriftConfig(
            reference_metadata_path=config.reference_metadata_path,
            current_metadata_path=config.current_metadata_path,
            report_dir=config.report_dir,
            report_json=config.report_json,
            report_html=config.report_html,
            max_share_drifted_columns=config.max_share_drifted_columns,
            min_rows=config.min_rows,
            enable=bool(config.enable),
            enable_mlflow=bool(config.enable_mlflow),
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )

    def get_data_lineage_config(self) -> DataLineageConfig:
        config = self.config.data_lineage
        create_directories([config.output_dir])

        return DataLineageConfig(
            output_dir=config.output_dir,
            lineage_json=config.lineage_json,
            lineage_md=config.lineage_md,
            include_paths=bool(config.include_paths),
            enable_mlflow=bool(config.enable_mlflow),
            mlflow_tracking_uri=config.mlflow_tracking_uri,
            mlflow_experiment_name=config.mlflow_experiment_name,
            mlflow_run_name=config.mlflow_run_name,
            mlflow_tags=_as_dict(config.mlflow_tags),
        )
