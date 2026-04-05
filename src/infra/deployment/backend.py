from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class DeploymentBackend(ABC):
    @abstractmethod
    def build_manifest(self, *, model_uri: str, output_dir: Path) -> Path: ...
