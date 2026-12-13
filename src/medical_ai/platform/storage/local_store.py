from __future__ import annotations

import shutil
from collections.abc import Iterable
from pathlib import Path

from .artifact_store import ArtifactStore


class LocalArtifactStore(ArtifactStore):
    """Local filesystem artifact adapter."""

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _target(self, key: str) -> Path:
        return self.root_dir / key.lstrip("/")

    def upload_file(self, local_path: Path, key: str) -> str:
        src = Path(local_path)
        dst = self._target(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return str(dst)

    def upload_dir(self, local_dir: Path, key_prefix: str = "") -> None:
        source = Path(local_dir)
        if not source.exists():
            return
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(source).as_posix()
            key = f"{key_prefix.strip('/')}/{rel}".strip("/")
            self.upload_file(path, key)

    def download_file(self, key: str, local_path: Path) -> Path:
        src = self._target(key)
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst

    def list_keys(self, key_prefix: str) -> Iterable[str]:
        prefix = self._target(key_prefix)
        if not prefix.exists():
            return []
        keys = []
        for path in prefix.rglob("*"):
            if path.is_file():
                keys.append(path.relative_to(self.root_dir).as_posix())
        return keys
