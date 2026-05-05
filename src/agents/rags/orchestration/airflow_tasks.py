from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.airflow_tasks.logging_utils import get_task_logger
from src.agents.rags.orchestration.ingestion_entrypoint import build_request, build_use_case


logger = get_task_logger(__name__)


def resolve_ingestion_request(params: dict[str, Any] | None) -> dict[str, Any]:
    request = build_request(params=params)
    logger.info(
        "rag_ingestion_request_resolved run_id=%s dataset=%s collection=%s tenant=%s",
        request.run_key,
        request.dataset_name,
        request.collection_name,
        request.tenant_id,
    )
    return request.model_dump()


def resolve_source_task(request_payload: dict[str, Any]) -> dict[str, Any]:
    request = build_request(request_payload)
    use_case = build_use_case(request)
    source = use_case.resolve_source(request)
    return {
        "source_files": source.source_files,
        "started_at_utc": datetime.now(tz=timezone.utc).isoformat(),
    }


def parse_chunk_task(request_payload: dict[str, Any], source_payload: dict[str, Any]) -> dict[str, Any]:
    request = build_request(request_payload)
    use_case = build_use_case(request)
    parsed = use_case.parse_and_chunk(request=request, source_files=source_payload["source_files"])
    return parsed.model_dump()


def index_task(request_payload: dict[str, Any], parse_payload: dict[str, Any]) -> dict[str, Any]:
    request = build_request(request_payload)
    use_case = build_use_case(request)
    indexed = use_case.embed_and_index(request=request, chunks_cache_path=parse_payload["chunks_cache_path"])
    return indexed.model_dump()


def persist_summary_task(
    request_payload: dict[str, Any],
    source_payload: dict[str, Any],
    parse_payload: dict[str, Any],
    index_payload: dict[str, Any],
) -> dict[str, Any]:
    request = build_request(request_payload)
    use_case = build_use_case(request)

    started_raw = source_payload.get("started_at_utc")
    started_at = datetime.fromisoformat(started_raw) if started_raw else datetime.now(tz=timezone.utc)

    persisted = use_case.persist_summary(
        request=request,
        total_documents=parse_payload["total_documents"],
        total_chunks=parse_payload["total_chunks"],
        indexed_chunks=index_payload["indexed_chunks"],
        started_at=started_at,
    )

    return {
        "status": "completed",
        "run_id": request.run_key,
        "summary_path": persisted.summary_path,
        "indexed_chunks": index_payload["indexed_chunks"],
        "total_chunks": parse_payload["total_chunks"],
    }


def emit_summary_metrics(summary_payload: dict[str, Any]) -> dict[str, Any]:
    logger.info(
        "rag_ingestion_completed run_id=%s indexed_chunks=%s total_chunks=%s summary_path=%s",
        summary_payload.get("run_id"),
        summary_payload.get("indexed_chunks"),
        summary_payload.get("total_chunks"),
        summary_payload.get("summary_path"),
    )
    return summary_payload
