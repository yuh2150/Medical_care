"""Compatibility name for the shared HAM10000 image dataset."""
from .model_trainer_dataset import HAM10000Dataset as HAM10000EvalDataset

__all__ = ["HAM10000EvalDataset"]
