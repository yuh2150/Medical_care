from __future__ import annotations

from pathlib import Path

from medical_ai.core.result import StageResult
from medical_ai.platform.deployment.backend import DeploymentBackend
from medical_ai.platform.observability.stages import StageObserver


class DeployerService:
    def __init__(self, backend: DeploymentBackend):
        self.backend = backend
        self.observer = StageObserver(stage="model_deployment")

    def run(self, *, model_uri: str, output_dir: str) -> StageResult[dict]:
        started = self.observer.stage_start(model_uri=model_uri)
        try:
            manifest = self.backend.build_manifest(model_uri=model_uri, output_dir=Path(output_dir))
            self.observer.stage_success(started, manifest=str(manifest))
            return StageResult[dict](
                stage="model_deployment",
                success=True,
                payload={"model_uri": model_uri, "manifest": str(manifest)},
                artifacts={"manifest": str(manifest)},
                started_at=StageResult.now(),
                finished_at=StageResult.now(),
                message="Deployment manifest generated.",
            )
        except Exception as exc:
            self.observer.stage_failure(started, exc, model_uri=model_uri)
            raise
