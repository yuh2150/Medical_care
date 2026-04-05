from typing import Optional

import boto3

from utils.env_vars import env_first


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url=env_first("S3_ENDPOINT_URL", "MINIO_ENDPOINT"),
        aws_access_key_id=env_first("S3_ACCESS_KEY", "MINIO_ACCESS_KEY", "MINIO_ROOT_USER"),
        aws_secret_access_key=env_first("S3_SECRET_KEY", "MINIO_SECRET_KEY", "MINIO_ROOT_PASSWORD"),
        region_name=env_first("S3_REGION", default="us-east-1") or "us-east-1",
    )


def upload_bytes(data: bytes, key: str, content_type: Optional[str] = None) -> str:
    bucket = env_first("S3_BUCKET", "MINIO_BUCKET", default="medicalcare") or "medicalcare"
    client = _s3_client()
    extra = {"ContentType": content_type} if content_type else None
    if extra:
        client.put_object(Bucket=bucket, Key=key, Body=data, **extra)
    else:
        client.put_object(Bucket=bucket, Key=key, Body=data)
    return f"s3://{bucket}/{key}"
