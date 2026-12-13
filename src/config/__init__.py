"""Compatibility import for ML configuration; RAG configuration lives in medical_ai.core.settings."""
from medical_ai.ml.config.configuration import ConfigurationManager

__all__ = ["ConfigurationManager"]
