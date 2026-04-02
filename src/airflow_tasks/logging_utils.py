import logging
from typing import Any, Dict


def get_task_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s %(levelname)s %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def log_task_failure(context: Dict[str, Any]) -> None:
    logger = get_task_logger("airflow.task")
    task_instance = context.get("task_instance")
    dag_id = getattr(task_instance, "dag_id", "unknown")
    task_id = getattr(task_instance, "task_id", "unknown")
    try_number = getattr(task_instance, "try_number", "unknown")
    logger.error(
        "Task failed: dag_id=%s task_id=%s try_number=%s",
        dag_id,
        task_id,
        try_number,
    )
