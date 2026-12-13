"""Generate deployment manifests for FastAPI or KServe from MLflow registry."""

from medical_ai.ml.components.model_deployer import ModelDeployer
from medical_ai.ml.config.configuration import ConfigurationManager
from medical_ai.ml.pipelines.artifact_sync import sync_artifacts_to_s3
from medical_ai.platform.observability.pipeline_logging import logger

STATE_NAME = "Model Deployment"


class ModelDeploymentTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config = ConfigurationManager().get_model_deployment_config()
        deployer = ModelDeployer(config)
        artifact = deployer.initiate_model_deployment()

        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = ModelDeploymentTrainingPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise
