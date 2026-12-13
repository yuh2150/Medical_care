"""Compatibility alias; implementation lives in medical_ai.ml.services.model.deployer_service."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("medical_ai.ml.services.model.deployer_service")
