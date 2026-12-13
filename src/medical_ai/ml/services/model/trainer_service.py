from __future__ import annotations

from medical_ai.core.result import StageResult
from medical_ai.ml.components.model_trainer import ModelTrainer
from medical_ai.platform.observability.stages import StageObserver


class ModelTrainerService:
    def __init__(self, trainer: ModelTrainer):
        self.trainer = trainer
        self.observer = StageObserver(stage="model_trainer")

    def run(self) -> StageResult[dict]:
        started = self.observer.stage_start()
        try:
            artifact = self.trainer.initiate_model_trainer()
            payload = artifact.__dict__
            result = StageResult[dict](
                stage="model_trainer",
                success=True,
                payload=payload,
                artifacts={
                    "best_model": artifact.best_model_path,
                    "metrics": artifact.metrics_path,
                    "history": artifact.history_path,
                },
                metrics={},
                started_at=StageResult.now(),
                finished_at=StageResult.now(),
                message=artifact.message,
            )
            self.observer.stage_success(started, best_model=artifact.best_model_path)
            return result
        except Exception as exc:
            self.observer.stage_failure(started, exc)
            raise
