"""Compatibility alias; implementation lives in medical_ai.orchestration.airflow.logging_utils."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("medical_ai.orchestration.airflow.logging_utils")
