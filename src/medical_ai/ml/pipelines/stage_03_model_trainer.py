"""Run ViT training for HAM10000 using artifacts from data transformation stage."""

from medical_ai.ml.components.model_trainer import ModelTrainer
from medical_ai.ml.config.configuration import ConfigurationManager
from medical_ai.ml.pipelines.artifact_sync import sync_artifacts_to_s3
from medical_ai.platform.observability.pipeline_logging import logger

STATE_NAME = "Model Trainer"


from medical_ai.ml.pipelines.artifacts import load_transformation_artifact as _build_transformation_artifact


class ModelTrainerTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config_manager = ConfigurationManager()
        data_artifact = _build_transformation_artifact(config_manager)
        trainer_config = config_manager.get_model_trainer_config()
        trainer = ModelTrainer(trainer_config, data_artifact)
        artifact = trainer.initiate_model_trainer()

        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = ModelTrainerTrainingPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise
