from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from medical_ai.platform.storage.s3_artifacts import S3ArtifactStore, S3Settings

from .artifact_store import ArtifactStore


class MinioArtifactStore(ArtifactStore):
    """MinIO adapter backed by S3-compatible client."""

    def __init__(self, settings: S3Settings):
        self._store = S3ArtifactStore(settings)

    def upload_file(self, local_path: Path, key: str) -> str:
        return self._store.upload_file(local_path, key)

    def upload_dir(self, local_dir: Path, key_prefix: str = "") -> None:
        self._store.upload_dir(local_dir, key_prefix)

    def download_file(self, key: str, local_path: Path) -> Path:
        return self._store.download_file(key, local_path)

    def list_keys(self, key_prefix: str) -> Iterable[str]:
        return self._store.list_keys(key_prefix)
