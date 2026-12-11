"""Benign manual task: verifies the runtime without data, model or clinical operations."""
import os
import sys
from datetime import UTC, datetime

from airflow.operators.python import PythonOperator

from airflow import DAG


def check_runtime():
    assert sys.version_info[:2] == (3, 12)
    assert os.getenv('MEDICALCARE_TRAINING_ENABLED', 'false') == 'false'
    assert os.getenv('MEDICALCARE_RAG_INGESTION_ENABLED', 'false') == 'false'
    return {'python': '3.12', 'training_executed': False, 'clinical_enabled': False}


with DAG('medicalcare_runtime_smoke', schedule=None, catchup=False, is_paused_upon_creation=True,
         start_date=datetime(2026, 1, 1, tzinfo=UTC), tags=['validation'], max_active_runs=1) as dag:
    PythonOperator(task_id='check_runtime', python_callable=check_runtime)
