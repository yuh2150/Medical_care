"""Run image transformation pipeline for HAM10000."""

import json
from pathlib import Path

from medical_ai.ml.components.data_transformation import DataTransformation
from medical_ai.ml.config.configuration import ConfigurationManager
from medical_ai.ml.domain.artifacts import DataIngestionArtifact, DataValidationArtifact
from medical_ai.ml.pipelines.artifact_sync import sync_artifacts_to_s3
from medical_ai.platform.observability.pipeline_logging import logger

STATE_NAME = "Data Transformation"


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


class DataTransformationTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config_manager = ConfigurationManager()
        ingestion_artifact = _build_ingestion_artifact(config_manager)
        validation_artifact = _build_validation_artifact(config_manager)

        transform_config = config_manager.get_data_transformation_config()
        transformer = DataTransformation(transform_config, ingestion_artifact, validation_artifact)
        transform_artifact = transformer.initiate_data_transformation()

        print("Transformation artifact:\n", transform_artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = DataTransformationTrainingPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise
