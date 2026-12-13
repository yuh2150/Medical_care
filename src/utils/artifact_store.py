"""Compatibility alias; implementation lives in medical_ai.platform.storage.s3_artifacts."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("medical_ai.platform.storage.s3_artifacts")
