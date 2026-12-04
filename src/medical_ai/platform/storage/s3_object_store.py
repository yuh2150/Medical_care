import hashlib
from urllib.parse import urlparse
from uuid import UUID

import boto3
from botocore.exceptions import ClientError

from medical_ai.application.ports import ObjectStorePort
from medical_ai.core.settings import ApplicationSettings


class S3ObjectStore(ObjectStorePort):
    def __init__(self, settings: ApplicationSettings):
        self._settings = settings
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
        )

    def put_bytes(self, data: bytes, key: str, *, content_type: str | None = None) -> str:
        extra = {"ContentType": content_type} if content_type else {}
        if self._settings.s3_server_side_encryption:
            extra["ServerSideEncryption"] = self._settings.s3_server_side_encryption
            if self._settings.s3_server_side_encryption == "aws:kms" and self._settings.s3_kms_key_id:
                extra["SSEKMSKeyId"] = self._settings.s3_kms_key_id
        self._client.put_object(Bucket=self._settings.s3_bucket, Key=key, Body=data, **extra)
        return f"s3://{self._settings.s3_bucket}/{key}"

    def uri_for_key(self, key: str) -> str:
        return f"s3://{self._settings.s3_bucket}/{key}"

    def get_bytes(self, uri: str) -> bytes:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
            raise ValueError("Object URI must use s3://bucket/key format")
        response = self._client.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        return response["Body"].read()

    def exists(self, uri: str) -> bool:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
            raise ValueError("Object URI must use s3://bucket/key format")
        try:
            self._client.head_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
        return True

    def delete(self, uri: str) -> None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or parsed.netloc != self._settings.s3_bucket or not parsed.path.strip("/"):
            raise ValueError("Object deletion is restricted to the configured bucket")
        self._client.delete_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))

    def list_keys(self, *, prefix: str, limit: int = 1000) -> tuple[list[str], bool]:
        if not prefix.startswith("inference/") or not 1 <= limit <= 1000:
            raise ValueError("Only bounded inference prefix inventory is supported")
        response = self._client.list_objects_v2(Bucket=self._settings.s3_bucket,
                                                Prefix=prefix, MaxKeys=limit)
        return [item["Key"] for item in response.get("Contents", [])], bool(response.get("IsTruncated"))

    def list_rag_document_keys(self, *, document_id: str, limit: int = 1000) -> tuple[list[str], bool]:
        """Read only one verified document namespace; caller must prove DB ownership."""
        if not 1 <= limit <= 1000 or str(UUID(document_id)) != document_id:
            raise ValueError("Valid document ID and bounded limit are required")
        response = self._client.list_objects_v2(Bucket=self._settings.s3_bucket,
            Prefix=f"rag/raw/{document_id}/", MaxKeys=limit)
        return [item["Key"] for item in response.get("Contents", [])], bool(response.get("IsTruncated"))

    def sha256_uri_bounded(self, uri: str, *, max_bytes: int = 20 * 1024 * 1024) -> str | None:
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or parsed.netloc != self._settings.s3_bucket or not parsed.path.lstrip("/").startswith("rag/raw/"):
            raise ValueError("RAG object ownership must be verified before hashing")
        response = self._client.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))
        body = response["Body"]
        try:
            if response.get("ContentLength", max_bytes + 1) > max_bytes:
                return None
            digest = hashlib.sha256()
            total = 0
            while part := body.read(min(1024 * 1024, max_bytes + 1 - total)):
                total += len(part)
                if total > max_bytes:
                    return None
                digest.update(part)
            return digest.hexdigest()
        finally:
            body.close()


def upload_bytes(data: bytes, key: str, content_type: str | None = None) -> str:
    """Compatibility helper; composition root should inject S3ObjectStore instead."""
    return S3ObjectStore(ApplicationSettings.from_env()).put_bytes(data, key, content_type=content_type)
