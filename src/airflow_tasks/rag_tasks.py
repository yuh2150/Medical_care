from __future__ import annotations

import time
from typing import Dict, Optional

from src.airflow_tasks.logging_utils import get_task_logger, log_task_success
from src.rag.core.settings import RagSettings
from src.rag.pipeline.ingestion_service import RagIngestionService


logger = get_task_logger(__name__)


def run_rag_ingestion(document_id: Optional[str] = None, batch_size: Optional[int] = None) -> Dict:
    """Airflow entrypoint for RAG ingestion orchestration.

    DAG should call this service function and avoid embedding business logic.
    """

    started = time.perf_counter()
    logger.info("Starting RAG ingestion task")
    try:
        settings = RagSettings.from_config()
        service = RagIngestionService(settings=settings)

        if document_id:
            result = service.ingest_document(document_id)
            payload = {
                "status": result.status,
                "document_id": result.document_id,
                "num_chunks": result.num_chunks,
                "source_uri": result.source_uri,
            }
            log_task_success("rag_ingestion_document", started)
            return payload

        payload = service.ingest_pending(batch_size=batch_size)
        log_task_success("rag_ingestion_batch", started)
        return payload
    except Exception:
        logger.exception("RAG ingestion task failed")
        raise
