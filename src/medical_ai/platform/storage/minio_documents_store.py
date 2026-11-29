from __future__ import annotations

from io import BytesIO
from typing import BinaryIO

from minio import Minio
from minio.error import S3Error

from src.core.errors import InvalidStoragePathError, StorageError
from src.logs.logger import logger
from medical_ai.core.settings import ApplicationSettings
from .documents_store import DocumentsStore



class MinioDocumentStore(DocumentsStore):
    """MinIO-backed document store for RAG source files."""

    def __init__(
        self,
        endpoint: str,
        access_key: str,
        secret_key: str,
        secure: bool = False,
    ) -> None:
        endpoint = (endpoint or "").strip()
        if not endpoint:
            raise ValueError("endpoint must not be empty")

        self._client = Minio(
            endpoint,
            access_key=access_key,
            secret_key=secret_key,
            secure=secure,
        )

    @classmethod
    def from_settings(cls, settings: ApplicationSettings) -> "MinioDocumentStore":
        return cls(
            endpoint=settings.s3_endpoint_url or "",
            access_key=settings.s3_access_key or "",
            secret_key=settings.s3_secret_key or "",
            secure=False,
        )

    @staticmethod
    def parse_s3_path(s3_path: str) -> tuple[str, str]:
        """Parse an S3-style path into (bucket, key)."""
        if not s3_path:
            raise InvalidStoragePathError("s3_path must not be empty")

        normalized = s3_path.strip()
        if not normalized:
            raise InvalidStoragePathError("s3_path must not be blank")

        if "://" in normalized and not normalized.startswith("s3://"):
            raise InvalidStoragePathError(
                f"Invalid storage path '{s3_path}'. Only s3:// scheme is supported."
            )

        raw = normalized[len("s3://") :] if normalized.startswith("s3://") else normalized
        bucket, sep, key = raw.partition("/")
        if not sep or not bucket or not key:
            raise InvalidStoragePathError(
                f"Invalid storage path '{s3_path}'. Expected format: s3://bucket/key"
            )

        key = key.strip("/")
        if not key:
            raise InvalidStoragePathError(
                f"Invalid storage path '{s3_path}'. Bucket or key is missing."
            )

        return bucket, key

    def ensure_bucket(self, bucket_name: str) -> None:
        try:
            if not self._client.bucket_exists(bucket_name):
                self._client.make_bucket(bucket_name)
                logger.info("Created bucket '%s'", bucket_name)
        except S3Error as exc:
            logger.exception("Failed to ensure bucket '%s'", bucket_name)
            raise StorageError(f"Failed to ensure bucket '{bucket_name}'") from exc

    def upload_stream(
        self,
        s3_path: str,
        data_stream: BinaryIO,
        data_length: int,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload an object from a byte stream to MinIO and return its path."""
        if data_length < 0:
            raise ValueError("data_length must be >= 0")

        bucket, key = self.parse_s3_path(s3_path)
        self.ensure_bucket(bucket)

        try:
            self._client.put_object(
                bucket_name=bucket,
                object_name=key,
                data=data_stream,
                length=data_length,
                content_type=content_type,
            )
            logger.info("Uploaded object to '%s'", s3_path)
            return s3_path
        except S3Error as exc:
            logger.exception("Failed to upload object to '%s'", s3_path)
            raise StorageError(f"Failed to upload object to '{s3_path}'") from exc

    def upload_bytes(
        self,
        s3_path: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        buffer = BytesIO(data)
        return self.upload_stream(
            s3_path=s3_path,
            data_stream=buffer,
            data_length=len(data),
            content_type=content_type,
        )

    def download_as_stream(self, s3_path: str) -> BytesIO:
        """Download an object into memory as BytesIO."""
        bucket, key = self.parse_s3_path(s3_path)

        response = None
        try:
            response = self._client.get_object(bucket_name=bucket, object_name=key)
            data = response.read()
            buffer = BytesIO(data)
            buffer.seek(0)

            logger.info("Downloaded object from '%s'", s3_path)
            return buffer
        except S3Error as exc:
            logger.exception("Failed to download object from '%s'", s3_path)
            raise StorageError(f"Failed to download object from '{s3_path}'") from exc
        finally:
            if response is not None:
                response.close()
                response.release_conn()

    def download_as_bytes(self, s3_path: str) -> bytes:
        return self.download_as_stream(s3_path).getvalue()

    def exists(self, s3_path: str) -> bool:
        bucket, key = self.parse_s3_path(s3_path)

        try:
            self._client.stat_object(bucket_name=bucket, object_name=key)
            return True
        except S3Error:
            return False
