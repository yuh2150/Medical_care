from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class IngestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    dataset_name: str = Field(default="environment_battery", min_length=1)
    dataset_folder: str = Field(default="/opt/airflow/data", min_length=1)
    collection_name: str = Field(default="rag-pipeline-environment-battery", min_length=1)
    persist_directory: str = Field(default="/opt/airflow/chroma", min_length=1)
    vector_backend: str = Field(default="qdrant", min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    batch_size: int = Field(default=64, ge=1, le=1024)
    overwrite: bool = False
    emit_metrics: bool = True

    @property
    def dataset_subfolder(self) -> str:
        return str(Path(self.dataset_folder) / self.dataset_name)

    @property
    def run_key(self) -> str:
        raw = "|".join(
            [
                self.dataset_name,
                self.collection_name,
                self.tenant_id,
                str(self.batch_size),
            ]
        )
        return sha256(raw.encode("utf-8")).hexdigest()[:16]


class ResolveSourceResponse(BaseModel):
    source_files: list[str]


class ParseChunkResponse(BaseModel):
    total_documents: int
    total_chunks: int
    chunks_cache_path: str


class IndexResponse(BaseModel):
    indexed_chunks: int


class PersistSummaryResponse(BaseModel):
    summary_path: str


class IngestionResult(BaseModel):
    status: str
    run_id: str
    collection_name: str
    tenant_id: str
    total_documents: int
    total_chunks: int
    indexed_chunks: int
    summary_path: str


class DagParams(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    dataset_name: str | None = None
    dataset_folder: str | None = None
    collection_name: str | None = None
    persist_directory: str | None = None
    vector_backend: str | None = None
    tenant_id: str | None = None
    batch_size: int | None = None
    overwrite: bool | None = None
    emit_metrics: bool | None = None

    @field_validator("batch_size")
    @classmethod
    def _validate_batch_size(cls, value: int | None) -> int | None:
        if value is None:
            return value
        if value < 1:
            raise ValueError("batch_size must be >= 1")
        return value

    def to_request(self, defaults: IngestionRequest) -> IngestionRequest:
        payload = defaults.model_dump()
        for key, value in self.model_dump().items():
            if value is not None:
                payload[key] = value
        return IngestionRequest.model_validate(payload)
