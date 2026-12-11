from __future__ import annotations

import time

from src.airflow_tasks.logging_utils import get_task_logger, log_task_success
from src.airflow_tasks.safety import require_training_enabled
from src.airflow_tasks.tasks import (
    run_data_ingestion,
    run_data_transformation,
    run_data_validation,
    run_model_evaluation,
    run_model_training,
)

logger = get_task_logger(__name__)


def run_training_orchestrator() -> dict:
    """Airflow-compatible wrapper that runs all training stages sequentially."""

    require_training_enabled()
    logger.info("Starting training orchestrator")
    started = time.perf_counter()
    outputs = {}
    try:
        outputs["ingestion"] = run_data_ingestion()
        outputs["validation"] = run_data_validation()
        outputs["transformation"] = run_data_transformation()
        outputs["training"] = run_model_training()
        outputs["evaluation"] = run_model_evaluation()
        log_task_success("training_orchestrator", started)
        return outputs
    except Exception:
        logger.exception("Training orchestrator failed")
        raise
