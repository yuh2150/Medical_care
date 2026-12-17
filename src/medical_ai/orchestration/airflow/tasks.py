"""Lightweight gated SCIN scheduler entry points; no training libraries imported during DAG parsing."""

import os
from pathlib import Path

from medical_ai.orchestration.airflow.safety import require_training_enabled


def _load_mlflow_tracking_uri():
    return os.getenv("AIRFLOW_MLFLOW_TRACKING_URI", "")


def _settings():
    import yaml

    root = Path(__file__).resolve().parents[4]
    profile = os.getenv("SKIN_TRAINING_CONFIG", "configs/skin22.yaml")
    return root, yaml.safe_load((root / profile).read_text())


def run_data_ingestion():
    require_training_enabled()
    from medical_ai.ml.skin.data import inspect

    root, cfg = _settings()
    if cfg.get("dataset") == "SKIN22":
        from medical_ai.ml.skin.data import save
        from medical_ai.ml.skin.skin22 import source_rows

        frame, receipt = source_rows(root / cfg["data"]["source"])
        receipt["scope"] = "FOLDER_AUDIT_ONLY"
        receipt["images"] = len(frame)
        save(root / ".cache/skin/labels.json", receipt)
        return receipt
    if cfg.get("dataset") == "PASSION":
        from medical_ai.ml.skin.data import save
        from medical_ai.ml.skin.passion import metadata

        _, receipt = metadata(root / cfg["data"]["source"])
        save(root / ".cache/skin/labels.json", receipt)
        return receipt
    return inspect(
        root / cfg["data"]["source"],
        root / ".cache/skin/labels.json",
        minimum_cases=cfg["data"]["minimum_cases_per_class"],
    )


def run_data_validation():
    require_training_enabled()
    from medical_ai.ml.skin.data import validate_manifest

    root, cfg = _settings()
    _, receipt = validate_manifest(root / cfg["data"]["dataset"])
    return receipt


def run_data_transformation():
    # The manifest is already split; augmentation occurs only inside the training loader.
    return run_data_validation()


def run_model_training():
    require_training_enabled()
    from medical_ai.ml.skin.pipeline import train

    root, cfg = _settings()
    output = Path(
        os.environ.get("SKIN_TRAIN_OUTPUT", os.environ.get("SCIN_TRAIN_OUTPUT", str(root / "artifacts/skin22/model")))
    )
    approval = os.getenv("SKIN_TRAINING_APPROVAL")
    return train(
        root / cfg["data"]["dataset"], output, cfg, execute=True, approval=Path(approval) if approval else None
    )


def run_model_evaluation():
    require_training_enabled()
    from medical_ai.ml.skin.pipeline import calibrate, evaluate

    root, cfg = _settings()
    model = Path(
        os.environ.get("SKIN_TRAIN_OUTPUT", os.environ.get("SCIN_TRAIN_OUTPUT", str(root / "artifacts/skin22/model")))
    )
    calibrate(root / cfg["data"]["dataset"], model)
    return evaluate(root / cfg["data"]["dataset"], model)
