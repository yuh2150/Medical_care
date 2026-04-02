from src.logs.logger import logger
from src.pipelines.stage_01_data_ingestion import DataIngestionTrainingPipeline
from src.pipelines.stage_02_data_validation import DataValidationTrainingPipeline
from src.pipelines.stage_03_data_transformation import DataTransformationTrainingPipeline
from src.pipelines.stage_03_model_trainer import ModelTrainerTrainingPipeline
from src.pipelines.stage_04_model_evaluation import ModelEvaluationTrainingPipeline
from src.pipelines.stage_05_model_registry import ModelRegistryTrainingPipeline
from src.pipelines.stage_06_model_packaging import ModelPackagingTrainingPipeline
from src.pipelines.stage_07_model_deployment import ModelDeploymentTrainingPipeline
from src.pipelines.stage_08_batch_prediction import BatchPredictionPipeline
from src.pipelines.stage_09_schema_enforcement import SchemaEnforcementPipeline
from src.pipelines.stage_10_data_drift import DataDriftPipeline
from src.pipelines.stage_11_data_lineage import DataLineagePipeline


def _run_stage(stage_name: str, pipeline) -> None:
   try:
      logger.info(f">>>>>> Stage {stage_name} started <<<<<<")
      pipeline.main()
      logger.info(f">>>>>> Stage {stage_name} completed <<<<<<\n\nx==========x")
   except Exception as e:
      logger.exception(e)
      raise e


if __name__ == "__main__":
   _run_stage("Data Ingestion", DataIngestionTrainingPipeline())
   _run_stage("Data Validation", DataValidationTrainingPipeline())
   _run_stage("Data Transformation", DataTransformationTrainingPipeline())
   _run_stage("Model Trainer", ModelTrainerTrainingPipeline())
   _run_stage("Model Evaluation", ModelEvaluationTrainingPipeline())
   _run_stage("Model Registry", ModelRegistryTrainingPipeline())
   _run_stage("Model Packaging", ModelPackagingTrainingPipeline())
   _run_stage("Model Deployment", ModelDeploymentTrainingPipeline())
   _run_stage("Batch Prediction", BatchPredictionPipeline())
   _run_stage("Schema Enforcement", SchemaEnforcementPipeline())
   _run_stage("Data Drift", DataDriftPipeline())
   _run_stage("Data Lineage", DataLineagePipeline())
   