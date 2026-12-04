from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Any

from medical_ai.domain.jobs import InferenceJob
from medical_ai.ml.domain.ports import ModelPredictorPort

__all__ = [
    "JobRepositoryPort",
    "ModelPredictorPort",
    "ModelRegistryPort",
    "ObjectStorePort",
    "UnitOfWork",
]


class ModelRegistryPort(ABC):
    """Consumed by internal model-promotion endpoints."""

    @abstractmethod
    def set_alias(self, *, model_name: str, model_version: str, alias: str, tracking_uri: str | None = None) -> None: ...

    @abstractmethod
    def transition_stage(self, *, model_name: str, model_version: str, stage: str, archive_existing_versions: bool, tracking_uri: str | None = None) -> None: ...


class ObjectStorePort(ABC):
    """Consumed by image upload and synchronous inference flows."""

    @abstractmethod
    def put_bytes(self, data: bytes, key: str, *, content_type: str | None = None) -> str: ...

    @abstractmethod
    def get_bytes(self, uri: str) -> bytes: ...

    @abstractmethod
    def exists(self, uri: str) -> bool: ...

    @abstractmethod
    def uri_for_key(self, key: str) -> str: ...

    @abstractmethod
    def delete(self, uri: str) -> None: ...


class JobRepositoryPort(ABC):
    """Consumed by API job creation/query and worker status updates."""

    @abstractmethod
    def add(self, job: InferenceJob) -> InferenceJob: ...

    @abstractmethod
    def get(self, job_id: str) -> InferenceJob | None: ...

    @abstractmethod
    def find_by_idempotency_hash(self, key_hash: str) -> InferenceJob | None: ...

    @abstractmethod
    def update(self, job_id: str, *, status: str, predictions: dict[str, Any] | None = None, report_uri: str | None = None, error_message: str | None = None) -> InferenceJob | None: ...


class UnitOfWork(AbstractContextManager["UnitOfWork"], ABC):
    """Transaction boundary for job repository operations."""

    jobs: JobRepositoryPort

    @abstractmethod
    def commit(self) -> None: ...

    @abstractmethod
    def rollback(self) -> None: ...
