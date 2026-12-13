from __future__ import annotations

from medical_ai.core.result import StageResult
from medical_ai.platform.observability.stages import StageObserver
from medical_ai.platform.registry.model_registry import ModelRegistryAdapter


class RegistryService:
    def __init__(self, adapter: ModelRegistryAdapter):
        self.adapter = adapter
        self.observer = StageObserver(stage="model_registry")

    def run(self, *, model_name: str, model_uri: str, alias: str, stage: str | None = None) -> StageResult[dict]:
        started = self.observer.stage_start(model_name=model_name)
        try:
            version = self.adapter.register(model_name, model_uri)
            self.adapter.set_alias(model_name, alias, version)
            if stage:
                self.adapter.transition_stage(model_name, version, stage, archive_existing_versions=True)
            self.observer.stage_success(started, model_name=model_name, version=version)
            return StageResult[dict](
                stage="model_registry",
                success=True,
                payload={"model_name": model_name, "model_uri": model_uri, "version": version, "alias": alias, "stage": stage},
                artifacts={},
                started_at=StageResult.now(),
                finished_at=StageResult.now(),
                message="Model registration completed.",
            )
        except Exception as exc:
            self.observer.stage_failure(started, exc, model_name=model_name)
            raise
