from src.logs.logger import logger
from src.core.errors import DomainError, ErrorCode
from medical_ai.ml.pipelines.stage_01_data_ingestion import DataIngestionTrainingPipeline
from medical_ai.ml.pipelines.stage_02_data_validation import DataValidationTrainingPipeline
from medical_ai.ml.pipelines.stage_03_data_transformation import DataTransformationTrainingPipeline
from medical_ai.ml.pipelines.stage_03_model_trainer import ModelTrainerTrainingPipeline
from medical_ai.ml.pipelines.stage_04_model_evaluation import ModelEvaluationTrainingPipeline
from medical_ai.ml.pipelines.stage_05_model_registry import ModelRegistryTrainingPipeline
from medical_ai.ml.pipelines.stage_06_model_packaging import ModelPackagingTrainingPipeline
from medical_ai.ml.pipelines.stage_07_model_deployment import ModelDeploymentTrainingPipeline
from medical_ai.ml.pipelines.stage_08_batch_prediction import BatchPredictionPipeline
from medical_ai.ml.pipelines.stage_09_schema_enforcement import SchemaEnforcementPipeline
from medical_ai.ml.pipelines.stage_10_data_drift import DataDriftPipeline
from medical_ai.ml.pipelines.stage_11_data_lineage import DataLineagePipeline
from src.utils.artifact_sync import sync_artifacts_to_s3
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
import os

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


if __name__ == "__main__":
   _run_stage("Data Ingestion", DataIngestionTrainingPipeline())
   # _run_stage("Data Validation", DataValidationTrainingPipeline())
   # _run_stage("Data Transformation", DataTransformationTrainingPipeline())
   # _run_stage("Model Trainer", ModelTrainerTrainingPipeline())
   # _run_stage("Model Evaluation", ModelEvaluationTrainingPipeline())
   # _run_stage("Model Registry", ModelRegistryTrainingPipeline())
   # _run_stage("Model Packaging", ModelPackagingTrainingPipeline())
   # _run_stage("Model Deployment", ModelDeploymentTrainingPipeline())
   # _run_stage("Batch Prediction", BatchPredictionPipeline())
   # _run_stage("Schema Enforcement", SchemaEnforcementPipeline())
   # _run_stage("Data Drift", DataDriftPipeline())
   # _run_stage("Data Lineage", DataLineagePipeline())
   