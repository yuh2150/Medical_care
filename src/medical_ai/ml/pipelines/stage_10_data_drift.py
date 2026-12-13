"""Run data drift detection between reference and current datasets."""

from medical_ai.ml.components.data_drift import DataDriftDetector
from medical_ai.ml.config.configuration import ConfigurationManager
from medical_ai.ml.pipelines.artifact_sync import sync_artifacts_to_s3
from medical_ai.platform.observability.pipeline_logging import logger

STATE_NAME = "Data Drift"


class DataDriftPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config_manager = ConfigurationManager()
        config = config_manager.get_data_drift_config()
        detector = DataDriftDetector(config)
        artifact = detector.run()
        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = DataDriftPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise
