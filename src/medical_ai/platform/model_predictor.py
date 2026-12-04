"""Compatibility import for the canonical MLflow serving predictor."""

from medical_ai.ml.infrastructure.pytorch_predictor import MlflowPyfuncPredictor

InferenceServiceModelPredictor = MlflowPyfuncPredictor

__all__ = ["InferenceServiceModelPredictor", "MlflowPyfuncPredictor"]
