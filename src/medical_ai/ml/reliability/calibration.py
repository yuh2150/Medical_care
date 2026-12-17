from __future__ import annotations

from itertools import pairwise

import numpy as np
import torch


def _validate(
    logits: np.ndarray, labels: np.ndarray, *, require_class_coverage: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or labels.ndim != 1 or len(logits) != len(labels) or len(labels) == 0:
        raise ValueError("Calibration logits and labels have incompatible shapes")
    if not np.isfinite(logits).all() or labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError("Calibration inputs contain invalid values")
    if require_class_coverage and (np.bincount(labels, minlength=logits.shape[1]) < 2).any():
        raise ValueError("Calibration set must contain every class and at least two rows per class")
    return logits, labels


def probabilities(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled -= scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


def calibration_metrics(
    logits: np.ndarray, labels: np.ndarray, *, temperature: float = 1.0, bins: int = 15
) -> dict[str, float]:
    # Evaluating a frozen calibration on a subgroup does not fit parameters and need not contain every class.
    logits, labels = _validate(logits, labels, require_class_coverage=False)
    probs = probabilities(logits, temperature)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lower, upper in pairwise(edges):
        mask = (confidence > lower) & (confidence <= upper)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidence[mask].mean()))
    one_hot = np.eye(probs.shape[1])[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {"ece": float(ece), "brier": brier, "nll": float(-np.log(probs[np.arange(len(labels)), labels]).mean())}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits, labels = _validate(logits, labels)
    tensor_logits = torch.tensor(logits, dtype=torch.float64)
    tensor_labels = torch.tensor(labels, dtype=torch.long)
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = torch.nn.functional.cross_entropy(tensor_logits / temperature, tensor_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.exp().clamp(0.05, 20.0).detach())
    if not np.isfinite(temperature):
        raise RuntimeError("Temperature optimization did not converge")
    return temperature
