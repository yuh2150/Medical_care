"""Run schema enforcement on incoming metadata."""

from medical_ai.ml.components.data_schema_enforcer import DataSchemaEnforcer
from medical_ai.ml.config.configuration import ConfigurationManager
from src.logs.logger import logger
from src.utils.artifact_sync import sync_artifacts_to_s3


STATE_NAME = "Schema Enforcement"


class SchemaEnforcementPipeline:
    def __init__(self) -> None:
        pass

    def main(self) -> None:
        config_manager = ConfigurationManager()
        config = config_manager.get_schema_enforcement_config()
        enforcer = DataSchemaEnforcer(config)
        artifact = enforcer.run()
        print(artifact)


if __name__ == "__main__":
    try:
        logger.info(f">>>>>> Stage {STATE_NAME} started <<<<<<")
        pipeline = SchemaEnforcementPipeline()
        pipeline.main()
        sync_artifacts_to_s3(cleanup=False)
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
