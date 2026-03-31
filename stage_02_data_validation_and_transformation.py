"""Run data validation and image transformation pipeline for HAM10000.

This script assumes you have already run stage_01_data_ingestion.py successfully
and that the ingestion artifact paths in DataIngestionConfig are correct.
"""

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import DataTransformation
from src.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
)

from src.observability.config import ObservabilitySettings
from src.observability.logging_config import setup_logging, get_logger
from src.observability.tracing import init_tracer


def main():
    # Init observability (logging + tracing)
    settings = ObservabilitySettings()
    setup_logging(settings)
    init_tracer(settings)
    logger = get_logger(__name__)

    # 1) Data ingestion (re-uses same config as stage_01)
    ingestion_config = DataIngestionConfig()
    ingestion = DataIngestion(ingestion_config)
    ingestion_artifact = ingestion.initiate_data_ingestion()
    logger.info("Data ingestion completed", artifact=ingestion_artifact)

    # 2) Data validation
    validation_config = DataValidationConfig()
    validator = DataValidation(validation_config, ingestion_artifact)
    validation_artifact = validator.initiate_data_validation()
    logger.info(
        "Data validation completed",
        report_file=validation_artifact.report_file_path,
        is_valid=validation_artifact.is_valid,
    )

    # 3) Data transformation (image preprocessing + train/val/test splits)
    transform_config = DataTransformationConfig()
    transformer = DataTransformation(transform_config, ingestion_artifact, validation_artifact)
    transform_artifact = transformer.initiate_data_transformation()
    logger.info("Data transformation completed", artifact=transform_artifact)

    # Print artifact summary for CLI usage
    print("Validation artifact:\n", validation_artifact)
    print("Transformation artifact:\n", transform_artifact)


if __name__ == "__main__":
    main()
