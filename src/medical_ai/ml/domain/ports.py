from __future__ import annotations

from abc import ABC, abstractmethod

from medical_ai.ml.domain.models import ModelIdentity, PredictionResult, ResolvedImage


class ModelPredictorPort(ABC):
    """Consumed only by the image prediction application use case."""

    @abstractmethod
    def predict_image(self, image: ResolvedImage, *, request_id: str | None = None) -> PredictionResult: ...

    @abstractmethod
    def load(self) -> object | None: ...

    @abstractmethod
    def reload(self) -> None: ...

    @abstractmethod
    def set_override(self, *, model_uri: str | None, model_name: str | None, model_alias: str | None) -> None: ...

    @abstractmethod
    def status(self) -> dict: ...


class ModelResolverPort(ABC):
    """Resolves MLflow URI, alias, and audit identity without API involvement."""

    @abstractmethod
    def resolve(self, *, model_uri: str | None, model_name: str, model_alias: str | None) -> ModelIdentity: ...
