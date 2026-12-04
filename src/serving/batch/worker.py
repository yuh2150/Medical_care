"""Deprecated compatibility shim for the historical Celery entrypoint."""

from medical_ai.workers.worker import celery_app, run_inference_job

__all__ = ["celery_app", "run_inference_job"]
