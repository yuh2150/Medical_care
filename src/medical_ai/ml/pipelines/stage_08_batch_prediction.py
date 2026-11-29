"""Run batch prediction on a folder of images and export a CSV."""

from medical_ai.ml.components.model_predictor import ModelPredictor
from medical_ai.ml.config.configuration import ConfigurationManager
from src.logs.logger import logger
from src.utils.artifact_sync import sync_artifacts_to_s3


STATE_NAME = "Batch Prediction"


class BatchPredictionPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config_manager = ConfigurationManager()
        pred_config = config_manager.get_model_prediction_config()
        predictor = ModelPredictor(pred_config)
        artifact = predictor.run()

        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = BatchPredictionPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
