"""Compatibility alias; implementation lives in medical_ai.platform.observability.pipeline_logging."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("medical_ai.platform.observability.pipeline_logging")
