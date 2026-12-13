"""Fresh ViT training on the versioned lesion-disjoint HAM10000 partitions."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from medical_ai.ml.components.model_trainer import ModelTrainer
from medical_ai.ml.config.entities import ModelTrainerConfig
from medical_ai.ml.domain.artifacts import DataTransformationArtifact
from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256
from scripts.project_status import record_task


def main() -> None:
    scope_path = Path("configs/ai_execution_scope.json")
    if scope_path.exists() and json.loads(scope_path.read_text()).get("dermatology_training") == "SUSPENDED_BY_USER":
        raise RuntimeError("Dermatology training is suspended by the current user request")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/skin_v2/dataset"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/skin_v2/training"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--task-id", default="skin_training")
    parser.add_argument(
        "--pretrained", required=True, help="Locally cached generic ImageNet ViT, NOT HAM10000 checkpoint"
    )
    args = parser.parse_args()
    criteria = [
        "Fresh initialization from generic pretrained ViT",
        "Audited lesion-disjoint complete dataset",
        "Checkpoint selection uses validation only",
        "Full fixed training schedule and provenance saved",
    ]
    record_task(args.task_id, "IN_PROGRESS", acceptance=criteria)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing an unbounded CPU training run")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("New training output must be empty; old checkpoint resume forbidden")
    audit = audit_manifests(args.dataset)
    if not audit["calibration_eligible"] or any(
        split["group_key"] != "lesion_id" for split in audit["splits"].values()
    ):
        raise ValueError("Dataset failed leakage/completeness gate")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OTEL_TRACING_ENABLED"] = "false"
    config = ModelTrainerConfig(
        root_dir=str(args.output),
        transforms_config_path=str(args.dataset / "transforms_config.json"),
        pretrained_model_name=args.pretrained,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.workers,
        learning_rate=0.0003,
        weight_decay=0.05,
        warmup_epochs=2,
        label_smoothing=0.1,
        enable_mlflow=False,
        mlflow_log_models=False,
        seed=42,
        early_stopping_patience=5,
        log_every_n_steps=500,
    )
    artifact = DataTransformationArtifact(
        **{
            **{f"{name}_dir": str(args.dataset / name) for name in ("train", "val", "test")},
            **{f"{name}_manifest_path": str(args.dataset / name / "manifest.csv") for name in ("train", "val", "test")},
        }
    )
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "seed": 42,
        "old_skin_checkpoint_used": False,
        "pretrained_source": args.pretrained,
        "source_pretrained_weights": {
            p.name: file_sha256(p) for p in Path(args.pretrained).iterdir() if p.suffix in {".safetensors", ".bin"}
        },
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "dataset": audit,
        "config": config.model_dump(),
        "test_tuning": False,
        "selection_metric": "validation macro_recall",
        "training_complete": False,
        "validation_only_execution": args.validation_only,
        "budget_basis": "Pre-existing ModelTrainerConfig default of 20 epochs"
        if args.epochs == 20
        else "Fixed four-epoch configs/params.yaml budget",
        "selection_inputs": ["training history", "validation macro_recall"],
    }
    provenance_path = args.output / "training_provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    trainer = ModelTrainer(config, artifact)
    if args.validation_only:
        from scripts.train_validation_only import train_validation_only

        result = train_validation_only(trainer)
    else:
        result = trainer.initiate_model_trainer()
    provenance.update(training_complete=True, model_sha256=file_sha256(result.best_model_path))
    provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    record_task(
        args.task_id,
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(provenance_path), result.best_model_path, result.metrics_path, result.history_path],
        details={"model_sha256": provenance["model_sha256"], "quality_acceptance": "NOT_YET_EVALUATED"},
    )
    print(json.dumps({"model_sha256": provenance["model_sha256"], "checkpoint": result.best_model_path}), flush=True)


if __name__ == "__main__":
    main()
