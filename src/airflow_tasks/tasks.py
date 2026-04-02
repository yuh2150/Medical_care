import json
import os
from pathlib import Path
from typing import Dict

from src.airflow_tasks.config import load_runtime_config
from src.airflow_tasks.logging_utils import get_task_logger
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.data_validation import DataValidation
from src.components.model_evaluator import ModelEvaluator
from src.components.model_trainer import ModelTrainer
from src.config.configuration import ConfigurationManager
from src.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)

logger = get_task_logger(__name__)


def _apply_mlflow_override(config_obj, mlflow_tracking_uri: str) -> None:
    if mlflow_tracking_uri:
        config_obj.mlflow_tracking_uri = mlflow_tracking_uri


def _build_ingestion_artifact(config_manager: ConfigurationManager) -> DataIngestionArtifact:
    config = config_manager.get_data_ingestion_config()
    return DataIngestionArtifact(
        zip_file_path=config.local_data_file,
        extracted_dir=config.unzip_dir,
        metadata_csv_path=f"{config.unzip_dir}/HAM10000_metadata.csv",
        image_part_1_dir=f"{config.unzip_dir}/HAM10000_images_part_1",
        image_part_2_dir=f"{config.unzip_dir}/HAM10000_images_part_2",
        status_file=config.status_file,
        message="Loaded ingestion artifact from disk.",
    )


def _build_validation_artifact(config_manager: ConfigurationManager) -> DataValidationArtifact:
    config = config_manager.get_data_validation_config()
    report_path = Path(config.report_file)
    if not report_path.exists():
        raise FileNotFoundError(f"Validation report not found: {report_path}")

    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    return DataValidationArtifact(
        metadata_csv_path=report.get("metadata_path", ""),
        report_file_path=str(report_path),
        num_rows=int(report.get("num_rows", 0)),
        num_missing_by_column=report.get("num_missing_by_column", {}),
        num_images_expected=int(report.get("num_images_expected", 0)),
        num_images_found=int(report.get("num_images_found", 0)),
        num_images_missing=int(report.get("num_images_missing", 0)),
        is_valid=bool(report.get("is_valid", False)),
        message="Loaded validation artifact from report.",
    )


def _build_transformation_artifact(config_manager: ConfigurationManager) -> DataTransformationArtifact:
    config = config_manager.get_data_transformation_config()
    root_dir = config.root_dir
    return DataTransformationArtifact(
        train_dir=f"{root_dir}/train",
        val_dir=f"{root_dir}/val",
        test_dir=f"{root_dir}/test",
        train_manifest_path=f"{root_dir}/train/manifest.csv",
        val_manifest_path=f"{root_dir}/val/manifest.csv",
        test_manifest_path=f"{root_dir}/test/manifest.csv",
        message="Loaded transformation artifact from disk.",
    )


def _load_mlflow_tracking_uri() -> str:
    runtime = load_runtime_config()
    uri = str(runtime.get("mlflow_tracking_uri") or "")
    if uri:
        os.environ["MLFLOW_TRACKING_URI"] = uri
    return uri


def run_data_ingestion() -> Dict:
    logger.info("Starting data ingestion task")
    try:
        mlflow_uri = _load_mlflow_tracking_uri()
        config_manager = ConfigurationManager()
        config = config_manager.get_data_ingestion_config()
        _apply_mlflow_override(config, mlflow_uri)
        ingestion = DataIngestion(config)
        artifact = ingestion.initiate_data_ingestion()
        logger.info("Data ingestion completed")
        return artifact.__dict__
    except Exception as exc:
        logger.exception("Data ingestion failed")
        raise exc


def run_data_validation() -> Dict:
    logger.info("Starting data validation task")
    try:
        mlflow_uri = _load_mlflow_tracking_uri()
        config_manager = ConfigurationManager()
        validation_config = config_manager.get_data_validation_config()
        _apply_mlflow_override(validation_config, mlflow_uri)
        ingestion_artifact = _build_ingestion_artifact(config_manager)
        validator = DataValidation(validation_config, ingestion_artifact)
        artifact = validator.initiate_data_validation()
        logger.info("Data validation completed")
        return artifact.__dict__
    except Exception as exc:
        logger.exception("Data validation failed")
        raise exc


def run_data_transformation() -> Dict:
    logger.info("Starting data transformation task")
    try:
        mlflow_uri = _load_mlflow_tracking_uri()
        config_manager = ConfigurationManager()
        transform_config = config_manager.get_data_transformation_config()
        _apply_mlflow_override(transform_config, mlflow_uri)
        ingestion_artifact = _build_ingestion_artifact(config_manager)
        validation_artifact = _build_validation_artifact(config_manager)
        transformer = DataTransformation(transform_config, ingestion_artifact, validation_artifact)
        artifact = transformer.initiate_data_transformation()
        logger.info("Data transformation completed")
        return artifact.__dict__
    except Exception as exc:
        logger.exception("Data transformation failed")
        raise exc


def run_model_training() -> Dict:
    logger.info("Starting model training task")
    try:
        mlflow_uri = _load_mlflow_tracking_uri()
        config_manager = ConfigurationManager()
        trainer_config = config_manager.get_model_trainer_config()
        _apply_mlflow_override(trainer_config, mlflow_uri)
        data_artifact = _build_transformation_artifact(config_manager)
        trainer = ModelTrainer(trainer_config, data_artifact)
        artifact = trainer.initiate_model_trainer()
        logger.info("Model training completed")
        return artifact.__dict__
    except Exception as exc:
        logger.exception("Model training failed")
        raise exc


def run_model_evaluation() -> Dict:
    logger.info("Starting model evaluation task")
    try:
        mlflow_uri = _load_mlflow_tracking_uri()
        config_manager = ConfigurationManager()
        eval_config = config_manager.get_model_evaluation_config()
        _apply_mlflow_override(eval_config, mlflow_uri)
        data_artifact = _build_transformation_artifact(config_manager)
        evaluator = ModelEvaluator(eval_config, data_artifact)
        artifact = evaluator.initiate_model_evaluation()
        logger.info("Model evaluation completed")
        return artifact.__dict__
    except Exception as exc:
        logger.exception("Model evaluation failed")
        raise exc
