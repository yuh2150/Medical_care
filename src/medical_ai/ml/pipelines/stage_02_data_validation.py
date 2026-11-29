"""Run data validation pipeline for HAM10000."""

from medical_ai.ml.components.data_ingestion import DataIngestion
from medical_ai.ml.components.data_validation import DataValidation
from medical_ai.ml.config.configuration import ConfigurationManager
from src.logs.logger import logger
from src.utils.artifact_sync import sync_artifacts_to_s3


STATE_NAME = "Data Validation"


class DataValidationTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config_manager = ConfigurationManager()

        ingestion_config = config_manager.get_data_ingestion_config()
        ingestion = DataIngestion(ingestion_config)
        ingestion_artifact = ingestion.initiate_data_ingestion()

        validation_config = config_manager.get_data_validation_config()
        validator = DataValidation(validation_config, ingestion_artifact)
        validation_artifact = validator.initiate_data_validation()

        print("Validation artifact:\n", validation_artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = DataValidationTrainingPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
