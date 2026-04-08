from __future__ import annotations

from enum import Enum
from typing import Optional


class ErrorCode(str, Enum):
    CONFIG_INVALID = "CONFIG_INVALID"
    CONFIG_MISSING = "CONFIG_MISSING"
    DATA_NOT_FOUND = "DATA_NOT_FOUND"
    DATA_INVALID = "DATA_INVALID"
    ARTIFACT_IO_ERROR = "ARTIFACT_IO_ERROR"
    EXTERNAL_SERVICE_ERROR = "EXTERNAL_SERVICE_ERROR"
    QUALITY_GATE_FAILED = "QUALITY_GATE_FAILED"
    MODEL_REGISTRY_ERROR = "MODEL_REGISTRY_ERROR"
    DEPLOYMENT_ERROR = "DEPLOYMENT_ERROR"
    PIPELINE_STAGE_FAILED = "PIPELINE_STAGE_FAILED"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"


class DomainError(Exception):
    """Base domain exception carrying a stable error code."""

    def __init__(self, message: str, *, code: ErrorCode = ErrorCode.UNKNOWN_ERROR, cause: Optional[Exception] = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.cause = cause


class ConfigError(DomainError):
    def __init__(self, message: str, *, cause: Optional[Exception] = None):
        super().__init__(message, code=ErrorCode.CONFIG_INVALID, cause=cause)


class ArtifactIOError(DomainError):
    def __init__(self, message: str, *, cause: Optional[Exception] = None):
        super().__init__(message, code=ErrorCode.ARTIFACT_IO_ERROR, cause=cause)


class QualityGateError(DomainError):
    def __init__(self, message: str, *, cause: Optional[Exception] = None):
        super().__init__(message, code=ErrorCode.QUALITY_GATE_FAILED, cause=cause)
        
class StorageError(Exception):
    """Raised when object storage operations fail."""


class InvalidStoragePathError(StorageError):
    """Raised when an S3/MinIO path is invalid."""


class EmbeddingInitializationError(Exception):
    """Raised when tokenizer or embedding model initialization fails."""
