"""Compatibility alias; implementation lives in medical_ai.orchestration.airflow.orchestrator_tasks."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("medical_ai.orchestration.airflow.orchestrator_tasks")
