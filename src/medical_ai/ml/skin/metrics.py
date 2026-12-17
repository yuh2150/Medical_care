"""Patient-clustered evaluation; absent evidence stays unavailable rather than passing."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from medical_ai.ml.reliability.calibration import calibration_metrics, probabilities
from medical_ai.ml.reliability.evaluation import selective_risk


def classification(logits, targets, classes, temperature=1.0):
    scores = probabilities(logits, temperature)
    predictions = scores.argmax(1)
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(classes))))
    details = classification_report(
        targets, predictions, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0
    )
    specificity = {}
    for i, label in enumerate(classes):
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        tn = matrix.sum() - matrix[i, :].sum() - fp
        specificity[label] = float(tn / (tn + fp)) if tn + fp else None
    try:
        auc = (
            roc_auc_score(targets, scores[:, 1])
            if len(classes) == 2
            else roc_auc_score(targets, scores, multi_class="ovr", average="macro")
        )
    except ValueError:
        auc = None
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(targets, predictions, labels=list(range(len(classes))), average="macro", zero_division=0)
        ),
        "macro_auroc_ovr": float(auc) if auc is not None and np.isfinite(auc) else None,
        "top_3_accuracy": float(
            np.mean(
                [
                    target in ranking
                    for target, ranking in zip(
                        targets, np.argsort(scores, axis=1)[:, -min(3, len(classes)) :], strict=True
                    )
                ]
            )
        ),
        "top_5_accuracy": float(
            np.mean(
                [
                    target in ranking
                    for target, ranking in zip(
                        targets, np.argsort(scores, axis=1)[:, -min(5, len(classes)) :], strict=True
                    )
                ]
            )
        ),
        "macro_precision": details["macro avg"]["precision"],
        "macro_recall": details["macro avg"]["recall"],
        "weighted_precision": details["weighted avg"]["precision"],
        "weighted_recall": details["weighted avg"]["recall"],
        "weighted_f1": details["weighted avg"]["f1-score"],
        "per_class": details,
        "specificity": specificity,
        "confusion_matrix": matrix.tolist(),
        "calibration": calibration_metrics(logits, targets, temperature=temperature),
        "risk_coverage": selective_risk(scores, targets),
    }


def binary_metrics(logits, labels, temperature=None):
    mask = np.isfinite(labels)
    if not mask.any():
        return {"status": "UNAVAILABLE_NO_OBSERVED_LABELS", "observed": 0}
    values, truth = np.asarray(logits)[mask], np.asarray(labels)[mask].astype(int)
    scores = 1 / (1 + np.exp(-np.clip(values, -80, 80)))
    both = len(np.unique(truth)) == 2
    result = {
        "observed": len(truth),
        "missing": int((~mask).sum()),
        "auroc": float(roc_auc_score(truth, scores)) if both else None,
        "auprc": float(average_precision_score(truth, scores)) if both else None,
        "calibration_status": "CALIBRATED" if temperature is not None else "CALIBRATION_UNAVAILABLE",
    }
    if temperature is not None:
        result["calibration"] = calibration_metrics(
            np.column_stack([np.zeros(len(values)), values]), truth, temperature=temperature
        )
    return result


def evaluate_predictions(
    frame,
    logits,
    classes,
    *,
    temperature=1.0,
    binary_logits=None,
    binary_temperature=None,
    bootstrap=200,
    minimum_subgroup_patients=20,
):
    frame = frame.reset_index(drop=True).copy()
    key = "patient_id" if "patient_id" in frame else "case_id"
    labels = frame.label.map({label: i for i, label in enumerate(classes)}).to_numpy()
    image = classification(logits, labels, classes, temperature)
    patients, patient_logits, patient_targets = [], [], []
    excluded = 0
    for patient, sub in frame.groupby(key, sort=True):
        if sub.label.nunique() != 1:
            excluded += 1
            continue
        patients.append(patient)
        patient_logits.append(logits[sub.index].mean(axis=0))
        patient_targets.append(labels[sub.index[0]])
    if not patients:
        raise ValueError("No single-label patient groups for patient-level evaluation")
    aggregated, truth = np.asarray(patient_logits), np.asarray(patient_targets)
    patient_report = classification(aggregated, truth, classes, temperature)
    # Resample patients, not their correlated views. Model/thresholds never refit in bootstrap.
    rng = np.random.default_rng(42)
    estimates = {"accuracy": [], "macro_f1": []}
    pred = aggregated.argmax(1)
    for _ in range(bootstrap):
        indices = rng.integers(0, len(patients), len(patients))
        estimates["accuracy"].append(float((pred[indices] == truth[indices]).mean()))
        estimates["macro_f1"].append(
            float(
                f1_score(
                    truth[indices], pred[indices], labels=list(range(len(classes))), average="macro", zero_division=0
                )
            )
        )
    intervals = {
        name: {"low": float(np.percentile(values, 2.5)), "high": float(np.percentile(values, 97.5))}
        for name, values in estimates.items()
        if values
    }
    groups = []
    if "age" in frame:
        age = pd.to_numeric(frame.age, errors="coerce")
        frame["age_group"] = pd.cut(age, [-1, 17, 39, 64, 150], labels=["0-17", "18-39", "40-64", "65+"]).astype(str)
    for column in ("skin_tone", "age_group", "data_source"):
        if column not in frame:
            continue
        for value, sub in frame.groupby(column, dropna=False):
            count = sub[key].nunique()
            item = {
                "dimension": column,
                "value": str(value),
                "patients": count,
                "images": len(sub),
                "status": "MEASURED" if count >= minimum_subgroup_patients else "INSUFFICIENT_PATIENTS",
            }
            if count >= minimum_subgroup_patients:
                item["image_metrics"] = classification(logits[sub.index], labels[sub.index], classes, temperature)
            groups.append(item)
    result = {
        "image_level": image,
        "patient_level": patient_report,
        "patient_count": len(patients),
        "patient_identity_scope": "SOURCE_PATIENT_ID"
        if key == "patient_id"
        else "DUPLICATE_OR_CASE_GROUP_NOT_PATIENT_INDEPENDENCE",
        "excluded_multidiagnosis_patients": excluded,
        "bootstrap_patient_ci95": intervals,
        "bootstrap_replicates": bootstrap,
        "subgroups": groups,
        "external_validation": "NOT_ESTABLISHED",
        "clinical_ood_validation": "NOT_ESTABLISHED",
    }
    if binary_logits is not None:
        observed = pd.to_numeric(frame.impetiginized, errors="coerce").to_numpy()
        result["impetiginized_image_level"] = binary_metrics(binary_logits, observed, binary_temperature)
        binary_scores, binary_labels = [], []
        for _, sub in frame.groupby(key, sort=True):
            truth_values = sub.impetiginized.dropna().unique()
            if len(truth_values) == 1:
                binary_scores.append(np.asarray(binary_logits)[sub.index].mean())
                binary_labels.append(truth_values[0])
        result["impetiginized_patient_level"] = binary_metrics(
            np.asarray(binary_scores), np.asarray(binary_labels), binary_temperature
        )
    return result


def reliability_diagram(logits, labels, output, temperature=1.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = probabilities(logits, temperature)
    confidence, correct = scores.max(1), scores.argmax(1) == labels
    points = []
    for lower in np.linspace(0, 0.9, 10):
        mask = (confidence >= lower) & (confidence < lower + 0.1 + (1e-9 if lower > 0.89 else 0))
        if mask.any():
            points.append((float(confidence[mask].mean()), float(correct[mask].mean())))
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.plot([0, 1], [0, 1], "--", color="gray")
    if points:
        axis.plot(*zip(*points, strict=True), marker="o")
    axis.set(xlabel="Mean calibrated confidence", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def ood_report(calibration_scores, id_scores, ood_scores):
    """Fit the diagnostic threshold ONLY to ID calibration; evaluate without refitting."""
    calibration_scores, id_scores, ood_scores = [
        np.asarray(x, dtype=float) for x in (calibration_scores, id_scores, ood_scores)
    ]
    if any(len(x) < 20 or not np.isfinite(x).all() for x in (calibration_scores, id_scores, ood_scores)):
        raise ValueError("OOD comparison needs at least20 finite observations in each cohort")
    threshold = float(np.quantile(calibration_scores, 0.05))
    truth = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    return {
        "method": "maximum_calibrated_class_probability",
        "threshold_fit_split": "calibration",
        "threshold": threshold,
        "auroc": float(roc_auc_score(truth, scores)),
        "id_acceptance_rate": float((id_scores >= threshold).mean()),
        "ood_false_acceptance_rate": float((ood_scores >= threshold).mean()),
        "clinical_validation": "NOT_ESTABLISHED",
        "runtime_policy_promotion": "BLOCKED",
    }


def training_curves(history, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row["epoch"] for row in history]
    for key in ("loss", "validation_loss"):
        axes[0].plot(epochs, [row[key] for row in history], label=key)
    for key in ("train_accuracy", "validation_accuracy"):
        axes[1].plot(epochs, [row[key] for row in history], label=key)
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def confusion_figure(matrix, classes, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(12, 10))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    axis.set_yticks(range(len(classes)), classes, fontsize=7)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Source label")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
