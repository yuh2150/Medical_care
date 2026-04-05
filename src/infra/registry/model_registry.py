from __future__ import annotations

from abc import ABC, abstractmethod


class ModelRegistryAdapter(ABC):
    @abstractmethod
    def register(self, model_name: str, model_uri: str) -> str: ...

    @abstractmethod
    def set_alias(self, model_name: str, alias: str, version: str) -> None: ...

    @abstractmethod
    def transition_stage(self, model_name: str, version: str, stage: str, archive_existing_versions: bool = True) -> None: ...
