from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from medical_ai.bootstrap.container import build_container


def resolve_ingestion_request(params: dict[str, Any] | None) -> dict[str, Any]:
    params = params or {}
    return {
        "dataset_folder": str(params.get("dataset_folder", "/opt/airflow/data")),
        "dataset_name": str(params.get("dataset_name", "documents")),
        "tenant_id": str(params.get("tenant_id", "default")),
    }


def resolve_source_task(request_payload: dict[str, Any]) -> dict[str, Any]:
    root = Path(request_payload["dataset_folder"]) / request_payload["dataset_name"]
    files = [str(path) for path in root.rglob("*") if path.is_file()]
    return {"source_files": files, "started_at_utc": datetime.now(tz=UTC).isoformat()}


def parse_chunk_task(request_payload: dict[str, Any], source_payload: dict[str, Any]) -> dict[str, Any]:
    # Parsing and chunking happen in the canonical service, after raw storage.
    return {"source_files": source_payload["source_files"]}


def index_task(request_payload: dict[str, Any], parse_payload: dict[str, Any]) -> dict[str, Any]:
    service = build_container().rag_service
    indexed = []
    for raw_path in parse_payload["source_files"]:
        path = Path(raw_path)
        result = service.ingest(
            tenant_id=request_payload["tenant_id"],
            source_name=path.name,
            content=path.read_bytes(),
        )
        indexed.append({"document_id": result.document.document_id,
                        "chunks_indexed": result.chunks_indexed, "prepared": result.prepared})
    return {"documents": indexed, "indexed_chunks": sum(item["chunks_indexed"] for item in indexed)}


def persist_summary_task(
    request_payload: dict[str, Any],
    source_payload: dict[str, Any],
    parse_payload: dict[str, Any],
    index_payload: dict[str, Any],
) -> dict[str, Any]:
    return {
        "status": "requires_promotion" if any(item["prepared"] for item in index_payload["documents"]) else "completed",
        "tenant_id": request_payload["tenant_id"],
        "total_documents": len(source_payload["source_files"]),
        "indexed_chunks": index_payload["indexed_chunks"],
    }


def emit_summary_metrics(summary_payload: dict[str, Any]) -> dict[str, Any]:
    return summary_payload
