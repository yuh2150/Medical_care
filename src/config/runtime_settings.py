from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from ..core.errors import ConfigError
from utils.env_vars import bool_env_first, env_first


class RuntimeSettings(BaseModel):
    """Typed runtime settings loaded from environment variables."""

    app_env: str = Field(default="dev")
    log_level: str = Field(default="INFO")
    artifacts_root: Path = Field(default=Path("artifacts"))
    mlflow_tracking_uri: Optional[str] = Field(default=None)

    artifact_backend: str = Field(default="local")
    metadata_backend: str = Field(default="local")

    minio_enabled: bool = Field(default=False)
    minio_endpoint: Optional[str] = Field(default=None)
    minio_bucket: Optional[str] = Field(default=None)

    postgres_enabled: bool = Field(default=False)
    postgres_url: Optional[str] = Field(default=None)

    def validate_or_raise(self) -> None:
        """Fail fast for backend-specific required runtime settings."""

        artifact_backend = (self.artifact_backend or "local").lower()
        metadata_backend = (self.metadata_backend or "local").lower()

        if artifact_backend in {"minio", "s3"} or self.minio_enabled:
            missing = []
            if not self.minio_endpoint:
                missing.append("S3_ENDPOINT_URL/MINIO_ENDPOINT")
            if not self.minio_bucket:
                missing.append("S3_BUCKET/MINIO_BUCKET")
            if missing:
                raise ConfigError(f"Missing MinIO/S3 runtime settings: {', '.join(missing)}")

        if metadata_backend in {"postgres", "sql"} or self.postgres_enabled:
            if not self.postgres_url:
                raise ConfigError(
                    "Missing Postgres runtime setting: APP_DATABASE_URL/DATABASE_URL/POSTGRES_URL"
                )

    @classmethod
    def from_env(cls) -> "RuntimeSettings":
        return cls(
            app_env=env_first("APP_ENV", default="dev") or "dev",
            log_level=env_first("APP_LOG_LEVEL", "LOG_LEVEL", default="INFO") or "INFO",
            artifacts_root=Path(env_first("ARTIFACTS_LOCAL_ROOT", "APP_ARTIFACTS_ROOT", default="artifacts") or "artifacts"),
            mlflow_tracking_uri=env_first("MLFLOW_TRACKING_URI"),
            artifact_backend=env_first("APP_ARTIFACT_BACKEND", default="local") or "local",
            metadata_backend=env_first("APP_METADATA_BACKEND", default="local") or "local",
            minio_enabled=bool_env_first("S3_ENABLED", default=False),
            minio_endpoint=env_first("S3_ENDPOINT_URL", "MINIO_ENDPOINT"),
            minio_bucket=env_first("S3_BUCKET", "MINIO_BUCKET"),
            postgres_enabled=bool_env_first("POSTGRES_ENABLED", default=False),
            postgres_url=env_first("APP_DATABASE_URL", "DATABASE_URL", "POSTGRES_URL"),
        )
