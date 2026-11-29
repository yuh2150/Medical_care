"""Register model in MLflow Model Registry with lifecycle stage transitions."""

from medical_ai.ml.components.model_registry import ModelRegistry
from medical_ai.ml.config.configuration import ConfigurationManager
from src.logs.logger import logger
from src.utils.artifact_sync import sync_artifacts_to_s3


STATE_NAME = "Model Registry"


class ModelRegistryTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config = ConfigurationManager().get_model_registry_config()
        registry = ModelRegistry(config)
        artifact = registry.initiate_model_registry()

        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = ModelRegistryTrainingPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
