from __future__ import annotations

from dataclasses import dataclass

from medical_ai.core.result import StageResult
from medical_ai.ml.services.data.ingestion_service import DataIngestionService
from medical_ai.ml.services.data.transformation_service import DataTransformationService
from medical_ai.ml.services.data.validation_service import DataValidationService
from medical_ai.ml.services.model.evaluator_service import ModelEvaluatorService
from medical_ai.ml.services.model.trainer_service import ModelTrainerService


@dataclass(slots=True)
class TrainingPipelineServices:
    ingestion: DataIngestionService
    validation: DataValidationService
    transformation: DataTransformationService
    trainer: ModelTrainerService
    evaluator: ModelEvaluatorService


class TrainingPipelineOrchestrator:
    """Thin orchestrator wrapper to support script and Airflow execution."""

    def __init__(self, services: TrainingPipelineServices):
        self.services = services

    def run(self) -> dict[str, StageResult[dict]]:
        outputs: dict[str, StageResult[dict]] = {}
        outputs["ingestion"] = self.services.ingestion.run()
        outputs["validation"] = self.services.validation.run()
        outputs["transformation"] = self.services.transformation.run()
        outputs["trainer"] = self.services.trainer.run()
        outputs["evaluator"] = self.services.evaluator.run()
        return outputs
