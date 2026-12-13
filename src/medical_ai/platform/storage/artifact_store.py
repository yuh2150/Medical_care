from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path


class ArtifactStore(ABC):
    @abstractmethod
    def upload_file(self, local_path: Path, key: str) -> str: ...

    @abstractmethod
    def upload_dir(self, local_dir: Path, key_prefix: str = "") -> None: ...

    @abstractmethod
    def download_file(self, key: str, local_path: Path) -> Path: ...

    @abstractmethod
    def list_keys(self, key_prefix: str) -> Iterable[str]: ...
