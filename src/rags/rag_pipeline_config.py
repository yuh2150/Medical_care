from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(slots=True)
class RagPipelineConfig:
    """Backward-compatible config holder for DAG defaults."""

    dataset_name: str = os.getenv("DATASET_NAME", "environment_battery")
    dataset_folder: str = os.getenv("INLINE_DATA_VOLUME", "/opt/airflow/data")
    persist_directory: str = os.getenv("PERSIST_DIRECTORY", "/opt/airflow/qdrant")
    vector_backend: str = os.getenv("VECTOR_BACKEND", "qdrant")
    tenant_id: str = os.getenv("TENANT_ID", "default")
    batch_size: int = int(os.getenv("RAG_BATCH_SIZE", "64"))
    overwrite: bool = os.getenv("RAG_OVERWRITE", "false").lower() in {"1", "true", "yes"}
    emit_metrics: bool = os.getenv("RAG_EMIT_METRICS", "true").lower() in {"1", "true", "yes"}

    @property
    def dataset_subfolder(self) -> str:
        return os.path.join(self.dataset_folder, self.dataset_name)

    @property
    def collection_name(self) -> str:
        safe_name = self.dataset_name.replace("_", "-").lower()
        return f"rag-pipeline-{safe_name}"


def sanitize_bucket_name(name: str) -> str:
    return name.replace("_", "-").lower()