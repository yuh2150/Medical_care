"""Compatibility entry point using the same explicit tenant/dataset contract as ingest_data."""
from __future__ import annotations

import time

from medical_ai.orchestration.airflow.logging_utils import get_task_logger, log_task_success
from medical_ai.orchestration.airflow.safety import require_ingestion_enabled
from medical_ai.rag.orchestration.airflow_tasks import index_task, resolve_ingestion_request, resolve_source_task

logger = get_task_logger(__name__)


def run_rag_ingestion(*, tenant_id: str, dataset_folder: str, dataset_name: str) -> dict:
    require_ingestion_enabled()
    started = time.perf_counter()
    request = resolve_ingestion_request({'tenant_id': tenant_id, 'dataset_folder': dataset_folder,
                                         'dataset_name': dataset_name})
    source = resolve_source_task(request)
    payload = index_task(request, {'source_files': source['source_files']})
    log_task_success('rag_ingestion_batch', started)
    return payload
