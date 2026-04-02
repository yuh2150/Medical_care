"""Package model artifacts for deployment."""

from src.components.model_packager import ModelPackager
from src.config.configuration import ConfigurationManager
from src.logs.logger import logger


STATE_NAME = "Model Packaging"


class ModelPackagingTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config = ConfigurationManager().get_model_packaging_config()
        packager = ModelPackager(config)
        artifact = packager.initiate_model_packaging()

        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = ModelPackagingTrainingPipeline()
        pipeline.main()
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
