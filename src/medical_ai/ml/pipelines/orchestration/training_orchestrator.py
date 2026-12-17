from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class StageService(Protocol):
    def run(self): ...


from medical_ai.core.result import StageResult


@dataclass(slots=True)
class TrainingPipelineServices:
    ingestion: StageService
    validation: StageService
    transformation: StageService
    trainer: StageService
    evaluator: StageService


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
