"""Generate data lineage visualization artifacts."""

from medical_ai.ml.components.data_lineage import DataLineageVisualizer
from medical_ai.ml.config.configuration import ConfigurationManager
from src.logs.logger import logger
from src.utils.artifact_sync import sync_artifacts_to_s3


STATE_NAME = "Data Lineage"


class DataLineagePipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config_manager = ConfigurationManager()
        config = config_manager.get_data_lineage_config()
        visualizer = DataLineageVisualizer(config)
        artifact = visualizer.run()
        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = DataLineagePipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
