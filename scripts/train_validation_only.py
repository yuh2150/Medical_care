"""Validation-only execution of the existing ViT trainer; never evaluates test images."""

from __future__ import annotations

import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from medical_ai.ml.components.model_trainer_dataset import HAM10000Dataset
from medical_ai.ml.domain.artifacts import ModelTrainerArtifact


def train_validation_only(trainer) -> ModelTrainerArtifact:
    trainer._validate_config()
    trainer._set_seed()
    config = trainer.config
    transforms = trainer._load_transforms_config()
    labels = transforms["class_labels"]
    mapping = {name: i for i, name in enumerate(labels)}
    frames = {
        name: trainer._load_split_manifest(getattr(trainer.data_artifact, f"{name}_dir")) for name in ("train", "val")
    }
    loaders = {
        name: DataLoader(
            HAM10000Dataset(frame, mapping, trainer._build_transforms(name, transforms)),
            batch_size=config.batch_size,
            shuffle=name == "train",
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            persistent_workers=config.num_workers > 0,
        )
        for name, frame in frames.items()
    }
    weights = trainer._compute_class_weights([mapping[label] for label in frames["train"].label], len(labels))
    criterion = nn.CrossEntropyLoss(weight=weights.to(trainer.device), label_smoothing=config.label_smoothing)
    model = trainer._build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = trainer._build_scheduler(optimizer)
    scaler = torch.amp.GradScaler("cuda", enabled=trainer.device.type == "cuda")
    history, best, stale, selected = {"train": [], "val": []}, -1.0, 0, None
    for epoch in range(config.num_epochs):
        training = trainer._train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, epoch)
        validation = trainer._evaluate(model, loaders["val"], criterion)
        scheduler.step()
        history["train"].append(training)
        history["val"].append(validation)
        if validation["macro_recall"] > best:
            best, stale, selected = validation["macro_recall"], 0, epoch
            torch.save(model.state_dict(), trainer.best_model_path)
        else:
            stale += 1
        trainer._save_checkpoint(model, optimizer, scheduler, scaler, epoch, best)
        trainer.history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train": training,
                    "validation": validation,
                    "selected_epoch": selected + 1,
                    "test_evaluated": False,
                }
            ),
            flush=True,
        )
        if stale >= config.early_stopping_patience:
            break
    metrics = {
        "selection_metric": "validation macro_recall",
        "best_score": best,
        "selected_epoch": selected + 1,
        "epochs_executed": len(history["val"]),
        "test_evaluated": False,
        "test_tuning": False,
        "class_labels": labels,
    }
    trainer.metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metadata = {
        "model_name": config.model_name,
        "num_classes": len(labels),
        "image_size": [224, 224],
        "normalization": transforms["normalization"],
        "class_labels": labels,
    }
    (trainer.root_dir / "inference_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return ModelTrainerArtifact(
        best_model_path=str(trainer.best_model_path),
        last_model_path=str(trainer.last_model_path),
        metrics_path=str(trainer.metrics_path),
        history_path=str(trainer.history_path),
        message="Validation-only training; test untouched by trainer",
    )
