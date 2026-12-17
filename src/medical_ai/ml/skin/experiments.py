"""Prepare single-factor experiments; never train or manufacture review approval."""

import copy
from pathlib import Path

import yaml

from .data import file_sha256, save, validate_manifest
from .gates import config_hash

ABLATIONS = {
    "baseline": {},
    "lower-head-lr": {"training.fine_tune_classifier_learning_rate": 1e-4},
    "rotation10": {"training.augmentation.rotation": 10},
    "no-color-jitter": {"training.augmentation.color_jitter": 0.0},
    "plateau": {"training.scheduler": "plateau"},
    "weight-decay": {"training.weight_decay": 0.05},
    "dropout": {"model.dropout": 0.5},
    "label-smoothing": {"training.label_smoothing": 0.1},
    "sqrt-class-weights": {"training.class_weight_power": 0.5},
}


def experiment_config(base: dict, name: str) -> dict:
    config = copy.deepcopy(base)
    for path, value in ABLATIONS[name].items():
        destination = config
        *parents, key = path.split(".")
        for parent in parents:
            destination = destination.setdefault(parent, {})
        destination[key] = value
    return config


def prepare_experiments(dataset: Path, output: Path, config: dict) -> dict:
    if config.get("dataset") != "SKIN22" or config.get("architecture") != "efficientnet_b0":
        raise ValueError("Ablations preserve Kaggle22 and EfficientNet-B0")
    _, receipt = validate_manifest(dataset)
    if output.exists():
        raise FileExistsError("Use a fresh experiment plan directory")
    output.mkdir(parents=True)
    experiments = []
    for name, changes in ABLATIONS.items():
        candidate = experiment_config(config, name)
        path = output / f"{name}.yaml"
        path.write_text(yaml.safe_dump(candidate, sort_keys=False), encoding="utf-8")
        # Deliberately incomplete. Reviewers must bind rights, audit and a matching smoke.
        save(
            output / f"{name}.review-template.json",
            {
                "approved": False,
                "reviewed_by": "",
                "reviewed_at": "",
                "upstream_rights_reviewed": False,
                "taxonomy_reviewed": False,
                "dataset_audit_reviewed": False,
                "config_sha256": config_hash(candidate),
                "manifest_sha256": receipt["manifest_sha256"],
                "validation_sha256": file_sha256(dataset / "validation.json"),
                "data_rights_evidence": "",
                "data_rights_sha256": "",
                "audit_receipt": "",
                "audit_sha256": "",
                "smoke_training_receipt": "",
                "smoke_training_sha256": "",
            },
        )
        experiments.append(
            {"name": name, "changes": changes, "config": str(path), "config_sha256": config_hash(candidate)}
        )
    result = {
        "scope": "EXPERIMENT_PLAN_ONLY_NOT_TRAINING",
        "manifest_sha256": receipt["manifest_sha256"],
        "test_used": False,
        "experiments": experiments,
        "best_configuration": "NOT_ESTABLISHED",
        "combination": "Only after single-factor evidence; fresh review/smoke required",
        "seeds": [42, 7, 123],
        "resolution": "DEFERRED: 224 contract retained until lower-cost ablations evaluated",
        "clinical_release": "BLOCKED",
    }
    save(output / "plan.json", result)
    return result
