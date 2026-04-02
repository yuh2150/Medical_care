"""Register model in MLflow Model Registry with lifecycle stage transitions."""

from src.components.model_registry import ModelRegistry
from src.config.configuration import ConfigurationManager
from src.logs.logger import logger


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
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
