import logging
from datetime import timedelta

import pendulum
from airflow.operators.python import PythonOperator

from airflow import DAG
from medical_ai.orchestration.airflow.config import load_runtime_config
from medical_ai.orchestration.airflow.logging_utils import log_task_failure
from medical_ai.orchestration.airflow.tasks import (
    run_data_ingestion,
    run_data_transformation,
    run_data_validation,
    run_model_evaluation,
    run_model_training,
)

logger = logging.getLogger(__name__)

runtime = load_runtime_config()

DEFAULT_ARGS = {
    "owner": "mlops",
    "retries": int(runtime.get("retries", 2)),
    "retry_delay": timedelta(seconds=int(runtime.get("retry_delay_seconds", 300))),
    "execution_timeout": timedelta(minutes=int(runtime.get("execution_timeout_minutes", 120))),
    "on_failure_callback": log_task_failure,
}

with DAG(
    dag_id="medicalcare_training_pipeline",
    default_args=DEFAULT_ARGS,
    start_date=pendulum.datetime(2024, 1, 1, tz="UTC"),
    schedule=None,
    is_paused_upon_creation=True,
    catchup=False,
    max_active_runs=1,
    tags=["medicalcare", "ml", "training"],
) as dag:
    ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=run_data_ingestion,
    )

    validation = PythonOperator(
        task_id="data_validation",
        python_callable=run_data_validation,
    )

    transformation = PythonOperator(
        task_id="data_transformation",
        python_callable=run_data_transformation,
    )

    training = PythonOperator(
        task_id="model_training",
        python_callable=run_model_training,
    )

    evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=run_model_evaluation,
    )

    ingestion >> validation >> transformation >> training >> evaluation
