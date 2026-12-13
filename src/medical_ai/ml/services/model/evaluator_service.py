from __future__ import annotations

import json
from pathlib import Path

from medical_ai.core.errors import QualityGateError
from medical_ai.core.result import StageResult
from medical_ai.ml.components.model_evaluator import ModelEvaluator
from medical_ai.platform.observability.stages import StageObserver


class ModelEvaluatorService:
    def __init__(self, evaluator: ModelEvaluator):
        self.evaluator = evaluator
        self.observer = StageObserver(stage="model_evaluator")

    def run(self) -> StageResult[dict]:
        started = self.observer.stage_start()
        try:
            artifact = self.evaluator.initiate_model_evaluation()
            quality_gate_payload = json.loads(Path(artifact.quality_gate_path).read_text(encoding="utf-8"))
            if not bool(quality_gate_payload.get("passed", False)):
                raise QualityGateError("Quality gate failed")
            metrics_path = artifact.metrics_path
            metrics_payload = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
            model_metrics = metrics_payload.get("metrics", {}) if isinstance(metrics_payload, dict) else {}
            self.observer.model_perf("ham10000-vit", "candidate", model_metrics)
            self.observer.stage_success(started, metrics_path=metrics_path)
            return StageResult[dict](
                stage="model_evaluator",
                success=True,
                payload=artifact.__dict__,
                artifacts={"quality_gate": artifact.quality_gate_path, "metrics": artifact.metrics_path},
                metrics={k: float(v) for k, v in model_metrics.items() if isinstance(v, (int, float))},
                started_at=StageResult.now(),
                finished_at=StageResult.now(),
                message=artifact.message,
            )
        except Exception as exc:
            self.observer.stage_failure(started, exc)
            raise
