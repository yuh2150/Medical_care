from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

from .calibration import probabilities


def evaluate_classification(logits: np.ndarray, labels: np.ndarray, *, temperature: float = 1.0) -> dict:
    probs = probabilities(logits, temperature)
    predictions = probs.argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, labels=list(range(probs.shape[1])))
    per_class = []
    for index in range(probs.shape[1]):
        tp = int(matrix[index, index])
        fn = int(matrix[index, :].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        tn = int(matrix.sum() - tp - fn - fp)
        per_class.append({
            "class_index": index,
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
        })
    return {
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_auroc_ovr": float(
            roc_auc_score(labels, probs[:, 1]) if probs.shape[1] == 2
            else roc_auc_score(labels, probs, multi_class="ovr", average="macro")
        ),
        "confusion_matrix": matrix.tolist(),
        "per_class": per_class,
    }


def evaluate_ood(in_distribution_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    in_scores = np.asarray(in_distribution_scores, dtype=float)
    out_scores = np.asarray(ood_scores, dtype=float)
    if len(in_scores) < 20 or len(out_scores) < 20 or not np.isfinite(in_scores).all() or not np.isfinite(out_scores).all():
        raise ValueError("OOD evaluation requires at least 20 finite scores per cohort")
    threshold = float(np.quantile(in_scores, 0.05))
    labels = np.concatenate([np.ones(len(in_scores)), np.zeros(len(out_scores))])
    scores = np.concatenate([in_scores, out_scores])
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "threshold_at_tpr95": threshold,
        "tpr": float((in_scores >= threshold).mean()),
        "fpr_at_tpr95": float((out_scores >= threshold).mean()),
    }


def selective_risk(probabilities_: np.ndarray, labels: np.ndarray,
                   coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.5)) -> list[dict[str, float]]:
    probs = np.asarray(probabilities_, dtype=float)
    labels = np.asarray(labels, dtype=int)
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    order = np.argsort(-confidence)
    rows = []
    for coverage in coverages:
        count = max(1, int(len(labels) * coverage))
        selected = order[:count]
        rows.append({"coverage": count / len(labels), "risk": float(1 - correct[selected].mean())})
    return rows


def prediction_drift(reference: np.ndarray, current: np.ndarray) -> dict[str, float]:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.shape != current.shape or reference.ndim != 1 or (reference < 0).any() or (current < 0).any():
        raise ValueError("Drift distributions must be non-negative vectors with matching shapes")
    if reference.sum() <= 0 or current.sum() <= 0:
        raise ValueError("Drift distributions must contain observations")
    p = reference / reference.sum()
    q = current / current.sum()
    midpoint = (p + q) / 2
    epsilon = 1e-12
    js = 0.5 * np.sum(p * np.log((p + epsilon) / (midpoint + epsilon)))
    js += 0.5 * np.sum(q * np.log((q + epsilon) / (midpoint + epsilon)))
    return {"jensen_shannon_divergence": float(js)}
