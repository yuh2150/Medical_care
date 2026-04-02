import os
from typing import Optional

import boto3


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL"),
        aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY"),
        region_name=os.getenv("S3_REGION", "us-east-1"),
    )


def upload_bytes(data: bytes, key: str, content_type: Optional[str] = None) -> str:
    bucket = os.getenv("S3_BUCKET", "medicalcare")
    client = _s3_client()
    extra = {"ContentType": content_type} if content_type else None
    if extra:
        client.put_object(Bucket=bucket, Key=key, Body=data, **extra)
    else:
        client.put_object(Bucket=bucket, Key=key, Body=data)
    return f"s3://{bucket}/{key}"
