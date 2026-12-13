from pathlib import Path

from dotenv import load_dotenv

from medical_ai.core.errors import DomainError, ErrorCode
from medical_ai.ml.pipelines.artifact_sync import sync_artifacts_to_s3
from medical_ai.ml.pipelines.stage_01_data_ingestion import DataIngestionTrainingPipeline
from medical_ai.platform.observability.pipeline_logging import logger


def _run_stage(stage_name: str, pipeline) -> None:
   try:
      logger.info(f">>>>>> Stage {stage_name} started <<<<<<")
      pipeline.main()

      synced = sync_artifacts_to_s3(cleanup=False)
      if synced:
         logger.info("Artifacts synced to S3/MinIO")

      logger.info(f">>>>>> Stage {stage_name} completed <<<<<<\n\nx==========x")
   except DomainError as e:
      logger.exception(f"{stage_name} failed with code={e.code}: {e.message}")
      raise
   except Exception as e:
      logger.exception(e)
      raise DomainError(
         message=f"{stage_name} failed with unexpected error",
         code=ErrorCode.PIPELINE_STAGE_FAILED,
         cause=e,
      ) from e


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[4] / ".env")
    _run_stage("Data Ingestion", DataIngestionTrainingPipeline())


if __name__ == "__main__":
    main()
