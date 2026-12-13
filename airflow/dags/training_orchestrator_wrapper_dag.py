import logging
from datetime import timedelta

import pendulum
from airflow.operators.python import PythonOperator

from airflow import DAG
from medical_ai.orchestration.airflow.logging_utils import log_task_failure
from medical_ai.orchestration.airflow.orchestrator_tasks import run_training_orchestrator

logger = logging.getLogger(__name__)

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(minutes=180),
    "on_failure_callback": log_task_failure,
}

with DAG(
    dag_id="medicalcare_training_orchestrator_wrapper",
    default_args=DEFAULT_ARGS,
    start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
    schedule=None,
    is_paused_upon_creation=True,
    catchup=False,
    max_active_runs=1,
    tags=["medicalcare", "ml", "orchestrator"],
) as dag:
    run_orchestrator = PythonOperator(
        task_id="run_training_orchestrator",
        python_callable=run_training_orchestrator,
    )
