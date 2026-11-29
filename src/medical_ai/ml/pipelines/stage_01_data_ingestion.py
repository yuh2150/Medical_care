from medical_ai.ml.config.configuration import ConfigurationManager
from medical_ai.ml.components.data_ingestion import DataIngestion
from src.logs.logger import logger
from src.utils.artifact_sync import sync_artifacts_to_s3

STATE_NAME = "Data Ingestion"

class DataIngestionTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config_manager = ConfigurationManager()
        ingestion_config = config_manager.get_data_ingestion_config()
        ingestion = DataIngestion(ingestion_config)
        artifact = ingestion.initiate_data_ingestion()
        print(artifact)

if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = DataIngestionTrainingPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e