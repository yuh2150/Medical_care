from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import boto3

from ..utils.env_vars import bool_env_first, env_first


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    return env_first(name, default=default)

@dataclass(frozen=True)
class S3Settings:
    endpoint_url: Optional[str]
    access_key: Optional[str]
    secret_key: Optional[str]
    region: str
    bucket: str
    prefix: str

    @staticmethod
    def from_env() -> "S3Settings":
        return S3Settings(
            endpoint_url=env_first("S3_ENDPOINT_URL", "MINIO_ENDPOINT"),
            access_key=env_first("S3_ACCESS_KEY", "MINIO_ACCESS_KEY", "MINIO_ROOT_USER"),
            secret_key=env_first("S3_SECRET_KEY", "MINIO_SECRET_KEY", "MINIO_ROOT_PASSWORD"),
            region=_env("S3_REGION", "us-east-1") or "us-east-1",
            bucket=env_first("S3_BUCKET", "MINIO_BUCKET", default="medicalcare") or "medicalcare",
            prefix=(env_first("S3_PREFIX", "MINIO_PREFIX", default="artifacts") or "artifacts").strip("/"),
        )


class S3ArtifactStore:
    def __init__(self, settings: S3Settings):
        self.settings = settings
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.endpoint_url,
            aws_access_key_id=settings.access_key,
            aws_secret_access_key=settings.secret_key,
            region_name=settings.region,
        )

    def _key(self, key: str) -> str:
        key = key.lstrip("/")
        if not self.settings.prefix:
            return key
        return f"{self.settings.prefix}/{key}" if key else self.settings.prefix

    def upload_file(self, local_path: Path, key: str) -> str:
        local_path = Path(local_path)
        if not local_path.exists():
            raise FileNotFoundError(str(local_path))
        full_key = self._key(key)
        self._client.upload_file(str(local_path), self.settings.bucket, full_key)
        return f"s3://{self.settings.bucket}/{full_key}"

    def upload_bytes(self, data: bytes, key: str, *, content_type: str = "application/octet-stream") -> str:
        full_key = self._key(key)
        self._client.put_object(
            Bucket=self.settings.bucket,
            Key=full_key,
            Body=data,
            ContentType=content_type,
        )
        return f"s3://{self.settings.bucket}/{full_key}"

    def download_bytes(self, key: str) -> bytes:
        full_key = self._key(key)
        response = self._client.get_object(Bucket=self.settings.bucket, Key=full_key)
        body = response.get("Body")
        if body is None:
            return b""
        return body.read()

    def upload_dir(self, local_dir: Path, key_prefix: str = "") -> None:
        local_dir = Path(local_dir)
        if not local_dir.exists():
            return
        for path in local_dir.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(local_dir).as_posix()
            key = f"{key_prefix.strip('/')}".strip("/")
            key = f"{key}/{rel}" if key else rel
            self.upload_file(path, key)

    def download_file(self, key: str, local_path: Path) -> Path:
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        full_key = self._key(key)
        self._client.download_file(self.settings.bucket, full_key, str(local_path))
        return local_path

    def list_keys(self, key_prefix: str) -> Iterable[str]:
        full_prefix = self._key(key_prefix).rstrip("/") + "/"
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.settings.bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []) or []:
                yield obj["Key"]

    def download_dir(self, key_prefix: str, local_dir: Path) -> Path:
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)

        full_prefix = self._key(key_prefix).rstrip("/") + "/"
        for full_key in self.list_keys(key_prefix):
            rel = full_key[len(full_prefix) :]
            if not rel or rel.endswith("/"):
                continue
            target = local_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            self._client.download_file(self.settings.bucket, full_key, str(target))
        return local_dir

def get_s3_store_from_env() -> Optional[S3ArtifactStore]:
    if not bool_env_first("S3_ENABLED", default=True):
        return None

    settings = S3Settings.from_env()
    if not settings.endpoint_url:
        return None

    if not settings.access_key or not settings.secret_key:
        return None

    return S3ArtifactStore(settings)
