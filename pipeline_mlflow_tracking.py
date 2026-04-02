"""End-to-end pipeline for HAM10000.

Runs ingestion -> validation/transformation -> training in a single process.
MLflow logging is handled inside each component (component-level tracking).
"""

from pathlib import Path

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.data_validation import DataValidation
from src.components.model_evaluator import ModelEvaluator
from src.components.model_registry import ModelRegistry
from src.components.model_packager import ModelPackager
from src.components.model_deployer import ModelDeployer
from src.components.model_trainer import ModelTrainer
from src.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelDeploymentConfig,
    ModelPackagingConfig,
    ModelRegistryConfig,
    ModelTrainerConfig,
)
from src.observability.config import ObservabilitySettings
from src.observability.logging_config import get_logger, setup_logging
from src.observability.tracing import init_tracer


def main():
    settings = ObservabilitySettings()
    setup_logging(settings)
    init_tracer(settings)
    logger = get_logger(__name__)

    trainer_cfg = ModelTrainerConfig()
    trainer_cfg.enable_mlflow = True
    eval_cfg = ModelEvaluationConfig()
    eval_cfg.enable_mlflow = True
    registry_cfg = ModelRegistryConfig()
    registry_cfg.enable_mlflow = True
    packaging_cfg = ModelPackagingConfig()
    packaging_cfg.enable_mlflow = True
    deployment_cfg = ModelDeploymentConfig()
    deployment_cfg.mlflow_tracking_uri = trainer_cfg.mlflow_tracking_uri
    ingestion_config = DataIngestionConfig()
    ingestion_config.enable_mlflow = True
    ingestion_config.mlflow_tracking_uri = trainer_cfg.mlflow_tracking_uri
    ingestion = DataIngestion(ingestion_config)
    ingestion_artifact = ingestion.initiate_data_ingestion()
    logger.info("Data ingestion completed", artifact=ingestion_artifact)

    validation_config = DataValidationConfig()
    validation_config.enable_mlflow = True
    validation_config.mlflow_tracking_uri = trainer_cfg.mlflow_tracking_uri
    validator = DataValidation(validation_config, ingestion_artifact)
    validation_artifact = validator.initiate_data_validation()

    transform_config = DataTransformationConfig()
    transform_config.enable_mlflow = True
    transform_config.mlflow_tracking_uri = trainer_cfg.mlflow_tracking_uri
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
