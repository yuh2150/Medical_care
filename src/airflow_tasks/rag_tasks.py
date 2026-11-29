from __future__ import annotations

import time
from typing import Dict, Optional

from src.airflow_tasks.logging_utils import get_task_logger, log_task_success
from medical_ai.rag.orchestration.airflow_tasks import index_task, resolve_ingestion_request, resolve_source_task


logger = get_task_logger(__name__)


def run_rag_ingestion(document_id: Optional[str] = None, batch_size: Optional[int] = None) -> Dict:
    """Airflow entrypoint for RAG ingestion orchestration.

    DAG should call this service function and avoid embedding business logic.
    """

    started = time.perf_counter()
    logger.info("Starting RAG ingestion task")
    try:
        params: dict = {}
        if batch_size is not None:
            params["batch_size"] = batch_size

        if document_id:
            params["document_id"] = document_id
        request = resolve_ingestion_request(params)
        source = resolve_source_task(request)
        payload = index_task(request, {"source_files": source["source_files"]})
        log_task_success("rag_ingestion_batch", started)
        return payload
    except Exception:
        logger.exception("RAG ingestion task failed")
        raise
