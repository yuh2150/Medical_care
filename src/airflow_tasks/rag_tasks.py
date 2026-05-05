from __future__ import annotations

import time
from typing import Dict, Optional

from src.airflow_tasks.logging_utils import get_task_logger, log_task_success
from src.agents.rags.orchestration.ingestion_entrypoint import build_request
from src.agents.rags.services.rag_ingestion_service import RagIngestionService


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

        # Document-level incremental ingestion is not yet implemented in src/rags.
        if document_id:
            logger.warning(
                "document_id parameter is currently ignored by src/rags ingestion: %s",
                document_id,
            )

        request = build_request(params)
        payload = RagIngestionService().run(request=request)
        log_task_success("rag_ingestion_batch", started)
        return payload
    except Exception:
        logger.exception("RAG ingestion task failed")
        raise
