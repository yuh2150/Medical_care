"""Compatibility alias; implementation lives in medical_ai.orchestration.airflow.safety."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("medical_ai.orchestration.airflow.safety")
