"""End-to-end pipeline for HAM10000.

Runs ingestion -> validation/transformation -> training in a single process.
MLflow logging is handled inside each component (component-level tracking).
"""

from pathlib import Path

from medical_ai.ml.components.data_ingestion import DataIngestion
from medical_ai.ml.components.data_transformation import DataTransformation
from medical_ai.ml.components.data_validation import DataValidation
from medical_ai.ml.components.model_evaluator import ModelEvaluator
from medical_ai.ml.components.model_registry import ModelRegistry
from medical_ai.ml.components.model_packager import ModelPackager
from medical_ai.ml.components.model_deployer import ModelDeployer
from medical_ai.ml.components.model_trainer import ModelTrainer
from medical_ai.ml.config.configuration import ConfigurationManager
from medical_ai.platform.observability.config import ObservabilitySettings
from medical_ai.platform.observability.logging_config import get_logger, setup_logging
from medical_ai.platform.observability.tracing import init_tracer


def main():
    settings = ObservabilitySettings()
    setup_logging(settings)
    init_tracer(settings)
    logger = get_logger(__name__)

    config_manager = ConfigurationManager()

    # Load all configs from YAML manifest (configs/config.yaml + includes + env overrides)
    ingestion_config = config_manager.get_data_ingestion_config()
    transform_config = config_manager.get_data_transformation_config()
    validation_config = config_manager.get_data_validation_config()
    trainer_cfg = config_manager.get_model_trainer_config()
    eval_cfg = config_manager.get_model_evaluation_config()
    registry_cfg = config_manager.get_model_registry_config()
    packaging_cfg = config_manager.get_model_packaging_config()
    deployment_cfg = config_manager.get_model_deployment_config()

    # Preserve previous behavior: force-enable MLflow in this all-in-one script.
    ingestion_config.enable_mlflow = True
    validation_config.enable_mlflow = True
    transform_config.enable_mlflow = True
    trainer_cfg.enable_mlflow = True
    eval_cfg.enable_mlflow = True
    registry_cfg.enable_mlflow = True
    packaging_cfg.enable_mlflow = True

    # Keep a convenient fallback: if deployment doesn't specify tracking URI, reuse trainer's.
    if not deployment_cfg.mlflow_tracking_uri:
        deployment_cfg.mlflow_tracking_uri = trainer_cfg.mlflow_tracking_uri

    # Also keep all stages consistent if some stage URI is missing.
    if trainer_cfg.mlflow_tracking_uri:
        for cfg in (ingestion_config, validation_config, transform_config, eval_cfg, registry_cfg, packaging_cfg):
            if not cfg.mlflow_tracking_uri:
                cfg.mlflow_tracking_uri = trainer_cfg.mlflow_tracking_uri
    ingestion = DataIngestion(ingestion_config)
    ingestion_artifact = ingestion.initiate_data_ingestion()
    logger.info("Data ingestion completed", artifact=ingestion_artifact)

    validator = DataValidation(validation_config, ingestion_artifact)
    validation_artifact = validator.initiate_data_validation()

    transformer = DataTransformation(transform_config, ingestion_artifact, validation_artifact)
    transform_artifact = transformer.initiate_data_transformation()
    logger.info("Data validation and transformation completed", artifact=transform_artifact)

    trainer = ModelTrainer(trainer_cfg, transform_artifact)
    trainer_artifact = trainer.initiate_model_trainer()
    logger.info("Training completed", artifact=trainer_artifact)

    evaluator = ModelEvaluator(eval_cfg, transform_artifact)
    eval_artifact = evaluator.initiate_model_evaluation()
    logger.info("Evaluation completed", artifact=eval_artifact)

    registry = ModelRegistry(registry_cfg)
    registry_cfg.trainer_run_id = trainer_artifact.trainer_run_id
    registry_cfg.logged_model_artifact_path = trainer_artifact.logged_model_artifact_path
    registry_artifact = registry.initiate_model_registry()
    logger.info("Registry completed", artifact=registry_artifact)

    packager = ModelPackager(packaging_cfg)
    package_artifact = packager.initiate_model_packaging()
    logger.info("Packaging completed", artifact=package_artifact)

    deployer = ModelDeployer(deployment_cfg)
    deployment_artifact = deployer.initiate_model_deployment()
    logger.info("Deployment manifest generated", artifact=deployment_artifact)


if __name__ == "__main__":
    main()
