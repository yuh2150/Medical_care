from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from src.core.result import StageResult
from src.services.data.ingestion_service import DataIngestionService
from src.services.data.transformation_service import DataTransformationService
from src.services.data.validation_service import DataValidationService
from src.services.model.evaluator_service import ModelEvaluatorService
from src.services.model.trainer_service import ModelTrainerService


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

    def run(self) -> Dict[str, StageResult[dict]]:
        outputs: Dict[str, StageResult[dict]] = {}
        outputs["ingestion"] = self.services.ingestion.run()
        outputs["validation"] = self.services.validation.run()
        outputs["transformation"] = self.services.transformation.run()
        outputs["trainer"] = self.services.trainer.run()
        outputs["evaluator"] = self.services.evaluator.run()
        return outputs
