"""Run ViT training for HAM10000 using artifacts from data transformation stage."""

from medical_ai.ml.components.model_trainer import ModelTrainer
from medical_ai.ml.config.configuration import ConfigurationManager
from src.entity.artifact_entity import DataTransformationArtifact
from src.logs.logger import logger
from src.utils.artifact_sync import sync_artifacts_to_s3


STATE_NAME = "Model Trainer"


def _build_transformation_artifact(config_manager: ConfigurationManager) -> DataTransformationArtifact:
    config = config_manager.get_data_transformation_config()
    root_dir = config.root_dir
    return DataTransformationArtifact(
        train_dir=f"{root_dir}/train",
        val_dir=f"{root_dir}/val",
        test_dir=f"{root_dir}/test",
        train_manifest_path=f"{root_dir}/train/manifest.csv",
        val_manifest_path=f"{root_dir}/val/manifest.csv",
        test_manifest_path=f"{root_dir}/test/manifest.csv",
        message="Loaded transformation artifact from disk.",
    )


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
        raise e
