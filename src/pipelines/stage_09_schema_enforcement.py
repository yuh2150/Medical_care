"""Run schema enforcement on incoming metadata."""

from src.components.data_schema_enforcer import DataSchemaEnforcer
from src.config.configuration import ConfigurationManager
from src.logs.logger import logger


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
        logger.info(f">>>>>> Stage {STATE_NAME} completed <<<<<<\n\nx==========x")
    except Exception as e:
        logger.exception(e)
        raise e
