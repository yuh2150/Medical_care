from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.decorators import task
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import get_current_context

from src.airflow_tasks.logging_utils import log_task_failure
from medical_ai.rag.orchestration.airflow_tasks import (
    emit_summary_metrics,
    index_task,
    parse_chunk_task,
    persist_summary_task,
    resolve_ingestion_request,
    resolve_source_task,
)


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "execution_timeout": timedelta(minutes=25),
    "on_failure_callback": log_task_failure,
}


with DAG(
    dag_id="ingest_data",
    default_args=default_args,
    description="Thin-orchestration RAG ingestion pipeline",
    schedule=None,
    catchup=False,
    start_date=datetime(2026, 1, 1),
    max_active_runs=1,
    tags=["rag", "ingestion", "mlops"],
    params={
        "dataset_name": "environment_battery",
        "dataset_folder": "/opt/airflow/data",
        "collection_name": "rag-pipeline-environment-battery",
        "persist_directory": "/opt/airflow/qdrant",
        "vector_backend": "qdrant",
        "tenant_id": "default",
        "batch_size": 64,
        "overwrite": False,
        "emit_metrics": True,
    },
) as dag:

    @task(task_id="resolve_config")
    def resolve_config_task() -> dict:
        ctx = get_current_context()
        # dag_run.conf overrides static DAG params for ad-hoc ingestion runs.
        dag_run_conf = (ctx.get("dag_run") or {}).conf if ctx.get("dag_run") else {}
        params = {**dict(ctx.get("params") or {}), **dict(dag_run_conf or {})}
        return resolve_ingestion_request(params)

    @task(task_id="resolve_source_documents", retries=2, retry_delay=timedelta(minutes=1))
    def resolve_source_documents_task(request_payload: dict) -> dict:
        return resolve_source_task(request_payload=request_payload)

    @task(task_id="parse_and_chunk_documents", retries=2, retry_delay=timedelta(minutes=1))
    def parse_and_chunk_documents_task(request_payload: dict, source_payload: dict) -> dict:
        return parse_chunk_task(request_payload=request_payload, source_payload=source_payload)

    @task(task_id="embed_and_index_chunks", retries=3, retry_delay=timedelta(minutes=2))
    def embed_and_index_chunks_task(request_payload: dict, parse_payload: dict) -> dict:
        return index_task(request_payload=request_payload, parse_payload=parse_payload)

    @task(task_id="persist_ingestion_metadata", retries=2, retry_delay=timedelta(minutes=1))
    def persist_ingestion_metadata_task(
        request_payload: dict,
        source_payload: dict,
        parse_payload: dict,
        index_payload: dict,
    ) -> dict:
        return persist_summary_task(
            request_payload=request_payload,
            source_payload=source_payload,
            parse_payload=parse_payload,
            index_payload=index_payload,
        )

    @task(task_id="emit_metrics_summary")
    def emit_metrics_summary_task(summary_payload: dict) -> dict:
        return emit_summary_metrics(summary_payload)

    request = resolve_config_task()
    source = resolve_source_documents_task(request)
    parsed = parse_and_chunk_documents_task(request, source)
    indexed = embed_and_index_chunks_task(request, parsed)
    summary = persist_ingestion_metadata_task(request, source, parsed, indexed)
    emit = emit_metrics_summary_task(summary)
    done = EmptyOperator(task_id="ingestion_done")

    request >> source >> parsed >> indexed >> summary >> emit >> done
