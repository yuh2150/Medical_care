"""One reproducible EfficientNet-B0 pipeline. Full training requires validated data and explicit execution."""

from __future__ import annotations

import copy
import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from medical_ai.ml.infrastructure.efficientnet import SkinCNN
from medical_ai.ml.infrastructure.image_preprocessing import (
    NORMALIZATION,
    PREPROCESSING_VERSION,
    preprocessing_hash,
    transform,
)
from medical_ai.ml.reliability.calibration import calibration_metrics, fit_temperature
from medical_ai.ml.reliability.evaluation import evaluate_classification

from .data import file_sha256, save, validate_manifest


class SkinImages(Dataset):
    def __init__(
        self, frame: pd.DataFrame, labels: list[str], *, augment: bool = False, binary: bool = False, augmentation=None
    ):
        self.frame, self.labels = frame.reset_index(drop=True), labels
        self.transform = transform(augment, **(augmentation or {}) if augment else {})
        self.binary = binary

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image_path) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        sample = tensor, self.labels.index(row.label)
        return (*sample, float(row.get("impetiginized", float("nan")))) if self.binary else sample


# Historical import compatibility; all active workflows use SkinImages.
ScinImages = SkinImages


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def logits_for(model, loader, device, *, include_binary=False):
    model.eval()
    logits, targets, binary_logits, binary_targets = [], [], [], []
    with torch.inference_mode():
        for images, labels, *observed in loader:
            if include_binary:
                classes, binary = model.forward_tasks(images.to(device))
                binary_logits.append(binary.float().cpu().numpy())
                binary_targets.append(observed[0].numpy())
            else:
                classes = model(images.to(device))
            logits.append(classes.float().cpu().numpy())
            targets.append(labels.numpy())
    if not logits:
        raise ValueError("Empty evaluation split")
    result = np.concatenate(logits), np.concatenate(targets)
    return (*result, np.concatenate(binary_logits), np.concatenate(binary_targets)) if include_binary else result


def masked_binary_loss(logits, targets, *, pos_weight=None):
    mask = torch.isfinite(targets)
    if not mask.any():
        return logits.sum() * 0
    if not torch.isin(targets[mask], torch.tensor([0.0, 1.0], device=targets.device)).all():
        raise ValueError("Binary labels must be 0/1/missing")
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], targets[mask], pos_weight=pos_weight)


def training_schedule(config: dict) -> tuple[int, int]:
    training = config["training"]
    head = int(training.get("head_epochs", 0))
    total = int(training["epochs"])
    fine = int(training.get("fine_tune_epochs", total - head))
    if head < 0 or fine < 1 or total != head + fine:
        raise ValueError("Training schedule must equal head epochs plus fine-tuning epochs")
    return head, fine


def stage_scheduler(optimizer, config: dict, stage: str, epochs: int):
    """Head warmup retains cosine; only the fine-tune scheduler is ablated."""
    kind = config.get("scheduler", "cosine") if stage == "fine_tune" else "cosine"
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    raise ValueError("Unsupported fine-tuning scheduler")


def class_loss_weights(counts: dict, labels: list[str], power: float, device):
    if not 0 <= power <= 1:
        raise ValueError("Class weight power must be in [0, 1]")
    weights = torch.tensor([counts[label] ** -power for label in labels], dtype=torch.float32, device=device)
    return weights / weights.mean()


def _atomic_checkpoint(path: Path, payload: dict) -> str:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    digest = file_sha256(path)
    path.with_suffix(".sha256").write_text(digest, encoding="ascii")
    return digest


def _resume_checkpoint(path: Path, config: dict, receipt: dict, *, smoke: bool) -> dict:
    if path.with_suffix(".sha256").read_text(encoding="ascii").strip() != file_sha256(path):
        raise ValueError("Resume checkpoint integrity mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    from .gates import config_hash

    if (
        checkpoint.get("training_checkpoint_version") != 1
        or checkpoint.get("config_sha256") != config_hash(config)
        or checkpoint.get("manifest_sha256") != receipt["manifest_sha256"]
        or checkpoint.get("class_labels") != receipt["classes"]
        or checkpoint.get("preprocessing_version") != PREPROCESSING_VERSION
        or checkpoint.get("smoke") != smoke
        or checkpoint.get("torch_version") != str(torch.__version__)
    ):
        raise ValueError("Resume configuration, dataset, runtime or checkpoint scope mismatch")
    if checkpoint.get("early_stopped") or checkpoint["next_epoch"] >= (
        1 if smoke else int(config["training"]["epochs"])
    ):
        raise ValueError("Training is already complete; do not resume or extend a completed experiment")
    return checkpoint


def _rng_state(generator):
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "loader": generator.get_state(),
        "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state, generator):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def train(
    dataset: Path,
    output: Path,
    config: dict,
    *,
    execute: bool = False,
    smoke: bool = False,
    approval: Path | None = None,
    resume: Path | None = None,
) -> dict:
    if not smoke and not execute:
        raise PermissionError("Full training requires --execute after dataset validation")
    print(f"Validating dataset manifest and image hashes: {dataset}", flush=True)
    frame, receipt = validate_manifest(dataset)
    if not smoke and (
        receipt["minimum_cases"] < config["data"]["minimum_cases_per_class"] or receipt.get("max_cases") is not None
    ):
        raise ValueError("Bounded smoke cohort cannot authorize full training")
    from .gates import config_hash, require_training_review

    if not smoke:
        require_training_review(dataset, receipt, config, approval)
    if output.exists():
        raise FileExistsError("Use a new model output; never overwrite experiments")
    cfg = config["training"]
    if config.get("input_size", 224) != 224:
        raise ValueError("Resolution changes require a separately versioned train/runtime preprocessing contract")
    if smoke and not 1 <= int(cfg.get("smoke_steps", 2)) <= 4:
        raise ValueError("Smoke training is capped at 1-4 batches")
    head_epochs, fine_epochs = training_schedule(config)
    resumed = _resume_checkpoint(resume, config, receipt, smoke=smoke) if resume else None
    if resumed and resumed["validation_sha256"] != file_sha256(dataset / "validation.json"):
        raise ValueError("Resume dataset validation receipt changed")
    output.mkdir(parents=True)
    mlflow = None
    run_context = nullcontext(None)
    if config.get("mlflow", {}).get("enabled"):
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment"])
        run_context = mlflow.start_run(
            run_id=resumed.get("mlflow_run_id") if resumed else None,
            run_name=f"{config.get('architecture', 'efficientnet_b0')}-{'smoke' if smoke else 'research'}",
        )
    with run_context as active_run:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if mlflow is not None:
            mlflow.log_params(
                {
                    "architecture": config.get("architecture", "efficientnet_b0"),
                    "config_sha256": config_hash(config),
                    "manifest_sha256": receipt["manifest_sha256"],
                    "smoke": smoke,
                    "head_epochs": head_epochs,
                    "fine_tune_epochs": fine_epochs,
                    "batch_size": cfg["batch_size"],
                    "imbalance": cfg.get("imbalance"),
                    "learning_rate": cfg["learning_rate"],
                    "classifier_learning_rate": cfg.get("classifier_learning_rate", cfg["learning_rate"]),
                    "fine_tune_classifier_learning_rate": cfg.get(
                        "fine_tune_classifier_learning_rate", cfg.get("classifier_learning_rate", cfg["learning_rate"])
                    ),
                    "fine_tune_scheduler": cfg.get("scheduler", "cosine"),
                    "classifier_dropout": config.get("model", {}).get("dropout", 0.3),
                    "class_weight_power": cfg.get("class_weight_power", 1.0),
                    "label_smoothing": cfg.get("label_smoothing", 0.05),
                    "weight_decay": cfg["weight_decay"],
                }
            )
            mlflow.log_dict(config, "training-config.json")
            mlflow.set_tags(
                {
                    "clinical_release": "BLOCKED",
                    "test_used": "false",
                    "scope": "PIPELINE_SMOKE_NOT_QUALIFICATION" if smoke else "RESEARCH_TRAINING",
                }
            )
            if approval:
                mlflow.set_tag("training_review_sha256", file_sha256(approval))
            if resume:
                mlflow.set_tag("resumed_checkpoint_sha256", file_sha256(resume))
        seed = int(config.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        device = torch.device("cpu" if smoke else cfg["device"])
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by this training configuration; no silent CPU full run")
        torch.set_num_threads(int(cfg.get("cpu_threads", 4)))
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        labels = receipt["classes"]
        architecture = config.get("architecture", "efficientnet_b0")
        binary_head = bool(config.get("model", {}).get("binary_head", False))
        model = SkinCNN(
            len(labels),
            pretrained=False if resumed else bool(cfg.get("pretrained", True)),
            architecture=architecture,
            binary_head=binary_head,
            dropout=float(config.get("model", {}).get("dropout", 0.3)),
        ).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if smoke:
            for p in model.backbone.parameters():
                p.requires_grad_(False)
        train_frame = frame[frame.split == "train"]
        patient_key = "patient_id" if "patient_id" in train_frame else "case_id"
        case_counts = train_frame.groupby("label")[patient_key].nunique()
        view_counts = train_frame.groupby(patient_key).size()
        weighted_ce = cfg.get("imbalance") in {"patient_sampling_weighted_cross_entropy", "weighted_cross_entropy"}
        weights = [
            1 / ((1 if weighted_ce else case_counts[row.label]) * view_counts[getattr(row, patient_key)])
            for row in train_frame.itertuples()
        ]
        generator = torch.Generator().manual_seed(seed)
        sampler = (
            None
            if cfg.get("imbalance") == "weighted_cross_entropy"
            else WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)
        )
        workers = 0 if smoke else int(cfg.get("num_workers", 4))
        common = {
            "batch_size": min(int(cfg["batch_size"]), 4) if smoke else int(cfg["batch_size"]),
            "num_workers": workers,
            "pin_memory": device.type == "cuda",
            "worker_init_fn": seed_worker,
            "generator": generator,
        }
        loader = DataLoader(
            SkinImages(train_frame, labels, augment=True, binary=binary_head, augmentation=cfg.get("augmentation")),
            sampler=sampler,
            shuffle=sampler is None,
            **common,
        )
        validation = DataLoader(SkinImages(frame[frame.split == "val"], labels), **common)
        optimizer = torch.optim.AdamW(
            [
                {"params": model.backbone.parameters(), "lr": float(cfg["learning_rate"])},
                {
                    "params": list(model.head.parameters())
                    + (list(model.binary_head.parameters()) if binary_head else []),
                    "lr": float(cfg.get("classifier_learning_rate", cfg["learning_rate"])),
                },
            ],
            lr=float(cfg["learning_rate"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        current_stage = resumed["stage"] if resumed else ("head" if smoke or head_epochs else "fine_tune")
        scheduler = stage_scheduler(
            optimizer, cfg, current_stage, head_epochs if current_stage == "head" else fine_epochs
        )
        amp = device.type == "cuda" and bool(cfg.get("amp", True))
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        class_weights = class_loss_weights(case_counts, labels, float(cfg.get("class_weight_power", 1.0)), device)
        criterion = nn.CrossEntropyLoss(
            weight=class_weights if weighted_ce else None, label_smoothing=float(cfg.get("label_smoothing", 0.05))
        )
        pos_weight = None
        if binary_head:
            observed = train_frame.drop_duplicates(patient_key).impetiginized.dropna()
            positives, negatives = observed.eq(1).sum(), observed.eq(0).sum()
            if positives == 0 or negatives == 0:
                raise ValueError("Binary training requires observed positives and negatives")
            pos_weight = torch.tensor(negatives / positives, dtype=torch.float32, device=device)
        best, state, stale, history, steps = -1.0, None, 0, [], 0
        start_epoch = 0
        if resumed:
            model.load_state_dict(resumed["state_dict"], strict=True)
            optimizer.load_state_dict(resumed["optimizer"])
            scheduler.load_state_dict(resumed["scheduler"])
            scaler.load_state_dict(resumed["scaler"])
            best, state, stale = resumed["best_score"], resumed["best_state"], resumed["stale"]
            history, steps, start_epoch = resumed["history"], resumed["steps"], resumed["next_epoch"]
            _restore_rng(resumed["rng"], generator)
        checkpoint_digest = None
        print(
            f"Training started | model={architecture} device={device} batch={common['batch_size']} "
            f"train_images={len(train_frame)} val_images={len(validation.dataset)} "
            f"head_epochs={head_epochs} fine_tune_epochs={fine_epochs} resume_epoch={start_epoch}",
            flush=True,
        )
        if active_run:
            print(f"MLflow run: {active_run.info.run_id}", flush=True)
        started = time.monotonic()
        for epoch in range(start_epoch, 1 if smoke else int(cfg["epochs"])):
            frozen = smoke or epoch < head_epochs
            stage = "head" if frozen else "fine_tune"
            if stage != current_stage:
                current_stage, stale = stage, 0
                for group, rate in zip(
                    optimizer.param_groups,
                    [
                        float(cfg["learning_rate"]),
                        float(
                            cfg.get(
                                "fine_tune_classifier_learning_rate",
                                cfg.get("classifier_learning_rate", cfg["learning_rate"]),
                            )
                        ),
                    ],
                    strict=True,
                ):
                    group["lr"] = group["initial_lr"] = rate
                scheduler = stage_scheduler(optimizer, cfg, stage, fine_epochs)
            for parameter in model.backbone.parameters():
                parameter.requires_grad_(not frozen)
            model.train()
            if frozen:
                model.backbone.eval()
            epoch_started = time.monotonic()
            print(
                f"Epoch {epoch + 1}/{1 if smoke else int(cfg['epochs'])} | stage={stage} "
                f"backbone_lr={optimizer.param_groups[0]['lr']:.3g} head_lr={optimizer.param_groups[1]['lr']:.3g}",
                flush=True,
            )
            losses = []
            train_correct = train_count = skipped_updates = epoch_updates = 0
            gradient_norms = []
            for batch_index, (images, targets, *binary_targets) in enumerate(loader, 1):
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    class_logits, binary_logits = model.forward_tasks(images)
                    loss = criterion(class_logits, targets)
                    if binary_head:
                        loss = loss + float(cfg.get("binary_loss_weight", 1.0)) * masked_binary_loss(
                            binary_logits, binary_targets[0].to(device).float(), pos_weight=pos_weight
                        )
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not amp and not torch.isfinite(gradient_norm):
                    raise RuntimeError("Non-finite training gradient")
                before_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if amp and scaler.get_scale() < before_scale:
                    skipped_updates += 1
                    print(
                        f"  batch {batch_index}/{len(loader)} | AMP update skipped; scale={scaler.get_scale():.0f}",
                        flush=True,
                    )
                    continue
                if not torch.isfinite(gradient_norm):
                    raise RuntimeError("Non-finite gradient after AMP update")
                gradient_norms.append(float(gradient_norm.detach().cpu()))
                epoch_updates += 1
                train_correct += int((class_logits.argmax(1) == targets).sum().detach().cpu())
                train_count += len(targets)
                losses.append(float(loss.detach().cpu()))
                steps += 1
                if batch_index == 1 or batch_index % 25 == 0 or batch_index == len(loader):
                    print(
                        f"  batch {batch_index}/{len(loader)} | train_loss={float(np.mean(losses)):.4f} "
                        f"train_acc={train_correct / train_count:.4f} updates={epoch_updates} "
                        f"elapsed={time.monotonic() - epoch_started:.1f}s",
                        flush=True,
                    )
                if smoke and steps >= int(cfg.get("smoke_steps", 2)):
                    break
            if epoch_updates == 0:
                raise RuntimeError("No finite optimizer update in epoch; do not accept a failed AMP smoke")
            print(f"  validating {len(validation.dataset)} images...", flush=True)
            logits, targets = logits_for(model, validation, device)
            if not np.isfinite(logits).all():
                raise RuntimeError("Non-finite validation logits")
            metrics = evaluate_classification(logits, targets)
            score = metrics["macro_f1"]
            history.append(
                {
                    "epoch": epoch + 1,
                    "loss": float(np.mean(losses)),
                    "validation": metrics,
                    "train_accuracy": train_correct / train_count,
                    "validation_accuracy": float((logits.argmax(1) == targets).mean()),
                    "validation_loss": float(nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(targets))),
                    "stage": stage,
                    "optimizer_updates": epoch_updates,
                    "amp_skipped_updates": skipped_updates,
                    "gradient_norm_max": max(gradient_norms),
                    "backbone_trainable": not frozen,
                    "backbone_gradient_present": any(
                        parameter.grad is not None for parameter in model.backbone.parameters()
                    ),
                    "backbone_learning_rate": optimizer.param_groups[0]["lr"],
                    "classifier_learning_rate": optimizer.param_groups[1]["lr"],
                }
            )
            if score > best:
                best, state, stale = (
                    score,
                    copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()}),
                    0,
                )
            else:
                stale += 1
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(score)
            else:
                scheduler.step()
            stop = not frozen and stale >= int(cfg["patience"])
            checkpoint_digest = _atomic_checkpoint(
                output / "last-training.pt",
                {
                    "training_checkpoint_version": 1,
                    "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "next_epoch": epoch + 1,
                    "stage": stage,
                    "early_stopped": stop,
                    "best_score": best,
                    "best_state": state,
                    "stale": stale,
                    "history": history,
                    "steps": steps,
                    "rng": _rng_state(generator),
                    "manifest_sha256": receipt["manifest_sha256"],
                    "validation_sha256": file_sha256(dataset / "validation.json"),
                    "class_labels": labels,
                    "preprocessing_version": PREPROCESSING_VERSION,
                    "smoke": smoke,
                    "config_sha256": config_hash(config),
                    "torch_version": str(torch.__version__),
                    "mlflow_run_id": active_run.info.run_id if active_run else None,
                },
            )
            save(
                output / "progress.json",
                {
                    "next_epoch": epoch + 1,
                    "stage": stage,
                    "best_validation_macro_f1": best,
                    "last_checkpoint_sha256": checkpoint_digest,
                    "history": history,
                },
            )
            if mlflow is not None:
                row = history[-1]
                mlflow.log_metrics(
                    {
                        "loss": row["loss"],
                        "val_macro_f1": score,
                        "val_accuracy": row["validation_accuracy"],
                        "val_loss": row["validation_loss"],
                        "train_accuracy": row["train_accuracy"],
                        "gradient_norm_max": row["gradient_norm_max"],
                        "amp_skipped_updates": skipped_updates,
                        "backbone_gradient_present": float(row["backbone_gradient_present"]),
                        "backbone_learning_rate": row["backbone_learning_rate"],
                        "classifier_learning_rate": row["classifier_learning_rate"],
                    },
                    step=epoch + 1,
                )
                mlflow.set_tags({"stage": stage, "last_checkpoint_sha256": checkpoint_digest})
                mlflow.log_artifact(str(output / "progress.json"))
            row = history[-1]
            print(
                f"Epoch {epoch + 1} complete | train_loss={row['loss']:.4f} val_loss={row['validation_loss']:.4f} "
                f"val_accuracy={row['validation_accuracy']:.4f} val_macro_f1={score:.4f} best_macro_f1={best:.4f} "
                f"patience={stale}/{cfg['patience']} elapsed={time.monotonic() - epoch_started:.1f}s "
                f"checkpoint={output / 'last-training.pt'}",
                flush=True,
            )
            if stop:
                print(f"Early stopping at epoch {epoch + 1}; best validation Macro-F1={best:.4f}", flush=True)
                break
        checkpoint = output / "model.pt"
        torch.save(
            {
                "state_dict": state,
                "class_labels": labels,
                "preprocessing_version": PREPROCESSING_VERSION,
                "architecture": architecture,
                "binary_head": binary_head,
            },
            checkpoint,
        )
        metadata = {
            "schema_version": receipt.get("schema_version", 1),
            "architecture": architecture,
            "binary_head": binary_head,
            "dataset": receipt.get("dataset", "SCIN"),
            "dataset_version": receipt.get("dataset_version", "scin-v1"),
            "taxonomy_reviewed": receipt.get("taxonomy_reviewed", False),
            "class_labels": labels,
            "image_size": [224, 224],
            "normalization": NORMALIZATION,
            "release_status": "RESEARCH_ONLY",
            "checkpoint_sha256": file_sha256(checkpoint),
            "preprocessing_version": PREPROCESSING_VERSION,
            "training_manifest_sha256": receipt["manifest_sha256"],
            "smoke": smoke,
            "classifier_dropout": float(config.get("model", {}).get("dropout", 0.3)),
        }
        if receipt.get("dataset") == "SKIN22":
            from .taxonomy import skin22_mapping

            metadata["class_mapping"] = skin22_mapping()
        save(output / "metadata.json", metadata)
        from .metrics import training_curves

        training_curves(history, output / "training-curves.png")
        result = {
            "scope": "PIPELINE_SMOKE_NOT_QUALIFICATION" if smoke else "RESEARCH_TRAINING",
            "history": history,
            "steps": steps,
            "best_validation_macro_f1": best,
            "seconds": time.monotonic() - started,
            "config": config,
            "versions": {"torch": torch.__version__},
            "config_sha256": config_hash(config),
            "manifest_sha256": receipt["manifest_sha256"],
            "test_used": False,
            "calibration_used": False,
            "release": "BLOCKED",
            "device": str(device),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            "last_checkpoint_sha256": checkpoint_digest,
            "resume_from_sha256": file_sha256(resume) if resume else None,
            "head_epochs": head_epochs,
            "max_fine_tune_epochs": fine_epochs,
        }
        save(output / "training.json", result)
        if mlflow is not None:
            result["mlflow_run_id"] = active_run.info.run_id
            save(output / "training.json", result)
            mlflow.log_artifacts(str(output))
        print(
            f"Training complete | epochs={len(history)} updates={steps} best_val_macro_f1={best:.4f} "
            f"best_model={checkpoint} clinical_release=BLOCKED",
            flush=True,
        )
        return result


def load_model(model_dir: Path):
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version", 1) >= 2:
        from .taxonomy import validate_taxonomy

        validate_taxonomy(metadata["class_labels"], metadata["dataset"])
    if metadata["image_size"] != [224, 224] or metadata["normalization"] != NORMALIZATION:
        raise ValueError("Preprocessing contract mismatch")
    if metadata.get("schema_version") == 3:
        from .taxonomy import skin22_mapping

        if metadata.get("class_mapping") != skin22_mapping():
            raise ValueError("Bilingual class mapping mismatch")
    if file_sha256(model_dir / "model.pt") != metadata["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch")
    model = SkinCNN(
        len(metadata["class_labels"]),
        architecture=metadata["architecture"],
        binary_head=metadata.get("binary_head", False),
        dropout=float(metadata.get("classifier_dropout", 0.3)),
    )
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    if (
        checkpoint.get("class_labels") != metadata["class_labels"]
        or checkpoint.get("preprocessing_version") != PREPROCESSING_VERSION
    ):
        raise ValueError("Checkpoint taxonomy/preprocessing mapping mismatch")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), metadata


def calibrate(dataset: Path, model_dir: Path) -> dict:
    frame, receipt = validate_manifest(dataset)
    model, metadata = load_model(model_dir)
    if metadata.get("schema_version", 1) >= 2 and (model_dir / "calibration.json").exists():
        raise FileExistsError("Keep calibration history immutable; create a new model version")
    if metadata["training_manifest_sha256"] != receipt["manifest_sha256"]:
        raise ValueError("Training/calibration dataset mismatch")
    binary = model.binary_head is not None
    loader = DataLoader(
        SkinImages(frame[frame.split == "calibration"], metadata["class_labels"], binary=binary), batch_size=16
    )
    outputs = logits_for(model, loader, torch.device("cpu"), include_binary=binary)
    logits, targets = outputs[:2]
    temperature = fit_temperature(logits, targets)
    from medical_ai.ml.reliability.artifacts import finalize_artifact

    before = calibration_metrics(logits, targets)
    after = calibration_metrics(logits, targets, temperature=temperature)
    artifact = finalize_artifact(
        {
            "schema_version": 1,
            "artifact_type": "temperature_scaling",
            "artifact_version": "scin-temperature-v1",
            "fit_split": "calibration",
            "leakage_check_passed": True,
            "model_sha256": metadata["checkpoint_sha256"],
            "preprocessing_sha256": preprocessing_hash(metadata),
            "preprocessing_version": PREPROCESSING_VERSION,
            "class_labels": metadata["class_labels"],
            "temperature": temperature,
            "validation_manifest_sha256": receipt["manifest_sha256"],
            "validation_count": len(targets),
            "validation_metrics": {
                "ece_before": before["ece"],
                "ece_after": after["ece"],
                "brier_before": before["brier"],
                "brier_after": after["brier"],
            },
        }
    )
    save(model_dir / "calibration.json", artifact)
    if binary:
        values, observed = outputs[2:]
        mask = np.isfinite(observed)
        if mask.sum() >= 2 and len(np.unique(observed[mask])) == 2:
            binary_values = np.column_stack([np.zeros(mask.sum()), values[mask]])
            binary_temperature = fit_temperature(binary_values, observed[mask].astype(int))
            before = calibration_metrics(binary_values, observed[mask].astype(int))
            after = calibration_metrics(binary_values, observed[mask].astype(int), temperature=binary_temperature)
            binary_artifact = {
                **artifact,
                "class_labels": ["NOT_IMPETIGINIZED", "IMPETIGINIZED"],
                "temperature": binary_temperature,
                "validation_count": int(mask.sum()),
                "validation_metrics": {
                    "ece_before": before["ece"],
                    "ece_after": after["ece"],
                    "brier_before": before["brier"],
                    "brier_after": after["brier"],
                },
            }
            save(model_dir / "binary-calibration.json", finalize_artifact(binary_artifact))
    return artifact


def evaluate(dataset: Path, model_dir: Path, *, consume_test: bool = False) -> dict:
    frame, receipt = validate_manifest(dataset)
    model, metadata = load_model(model_dir)
    if metadata["training_manifest_sha256"] != receipt["manifest_sha256"]:
        raise ValueError("Evaluation dataset mismatch")
    split = "test" if consume_test else "val"
    output = model_dir / f"{split}-evaluation.json"
    if output.exists():
        raise FileExistsError("Evaluation receipt already exists; retain frozen evidence")
    from medical_ai.ml.reliability.artifacts import CalibrationArtifact

    calibration = CalibrationArtifact.load(model_dir / "calibration.json")
    if (
        calibration.fit_split != "calibration"
        or calibration.validation_manifest_sha256 != receipt["manifest_sha256"]
        or not calibration.compatible(
            model_sha256=metadata["checkpoint_sha256"],
            preprocessing_sha256=preprocessing_hash(metadata),
            preprocessing_version=PREPROCESSING_VERSION,
            class_labels=metadata["class_labels"],
        )
    ):
        raise ValueError("Calibration provenance mismatch")
    binary = model.binary_head is not None
    selected = frame[frame.split == split].reset_index(drop=True)
    loader = DataLoader(SkinImages(selected, metadata["class_labels"], binary=binary), batch_size=16)
    outputs = logits_for(model, loader, torch.device("cpu"), include_binary=binary)
    logits, targets = outputs[:2]
    result = {
        "split": split,
        "samples": len(targets),
        "manifest_sha256": receipt["manifest_sha256"],
        "model_sha256": metadata["checkpoint_sha256"],
        "metrics": evaluate_classification(logits, targets),
        "accuracy": float((logits.argmax(1) == targets).mean()),
        "calibration": calibration_metrics(logits, targets, temperature=calibration.temperature),
        "classification_report": None,
        "release": "BLOCKED_INDEPENDENT_REVIEW_AND_OOD_REQUIRED",
    }
    from sklearn.metrics import classification_report

    result["classification_report"] = classification_report(
        targets,
        logits.argmax(1),
        labels=list(range(len(metadata["class_labels"]))),
        target_names=metadata["class_labels"],
        output_dict=True,
        zero_division=0,
    )
    from .metrics import evaluate_predictions, reliability_diagram

    binary_temperature = None
    binary_path = model_dir / "binary-calibration.json"
    if binary and binary_path.is_file():
        candidate = CalibrationArtifact.load(binary_path)
        if (
            candidate.fit_split != "calibration"
            or candidate.validation_manifest_sha256 != receipt["manifest_sha256"]
            or not candidate.compatible(
                model_sha256=metadata["checkpoint_sha256"],
                preprocessing_sha256=preprocessing_hash(metadata),
                preprocessing_version=PREPROCESSING_VERSION,
                class_labels=["NOT_IMPETIGINIZED", "IMPETIGINIZED"],
            )
        ):
            raise ValueError("Binary calibration provenance mismatch")
        binary_temperature = candidate.temperature
    result["evaluation"] = evaluate_predictions(
        selected,
        logits,
        metadata["class_labels"],
        temperature=calibration.temperature,
        binary_logits=outputs[2] if binary else None,
        binary_temperature=binary_temperature,
    )
    reliability_diagram(logits, targets, model_dir / f"{split}-reliability.png", calibration.temperature)
    from .quality import quality_gate

    result["quality_gate"] = quality_gate(
        {"accuracy": result["accuracy"], **result["metrics"]}, result["calibration"], {"p95_ms": None}
    )
    result["latency_scope"] = "NOT_MEASURED; no fabricated request-latency pass"
    from .metrics import confusion_figure

    confusion_figure(
        result["metrics"]["confusion_matrix"],
        metadata["class_labels"],
        model_dir / f"{split}-confusion.png",
    )
    result["severe_class_review"] = {
        name: result["classification_report"][name]
        for name in ("SkinCancer", "Lupus", "Vasculitis")
        if name in result["classification_report"]
    }
    save(output, result)
    save(model_dir / "quality_gate.json", result["quality_gate"])
    return result


def export_onnx(model_dir: Path) -> dict:
    import onnxruntime as ort

    model, metadata = load_model(model_dir)
    path = model_dir / "model.onnx"
    export_model = (TaskExport(model) if model.binary_head is not None else model).eval()
    names = ["logits", "impetiginized_logits"] if model.binary_head is not None else ["logits"]
    torch.onnx.export(
        export_model,
        (torch.zeros(1, 3, 224, 224),),
        str(path),
        input_names=["images"],
        output_names=names,
        dynamic_axes={key: {0: "batch"} for key in ["images", *names]},
        opset_version=17,
        dynamo=False,
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    errors = []
    generator = torch.Generator().manual_seed(42)
    with torch.inference_mode():
        for n in (1, 1, 2):
            image = torch.rand(n, 3, 224, 224, generator=generator)
            reference = export_model(image)
            references = reference if isinstance(reference, tuple) else (reference,)
            actual = session.run(None, {"images": image.numpy()})
            for expected, measured in zip(references, actual, strict=True):
                errors.append(float(np.abs(expected.numpy() - measured).max()))
                np.testing.assert_allclose(measured, expected.numpy(), atol=1e-4, rtol=1e-3)
    metadata["onnx_sha256"] = file_sha256(path)
    save(model_dir / "metadata.json", metadata)
    result = {
        "max_absolute_errors": errors,
        "scope": "3 tensor probes; not dataset quality",
        "passed": True,
        "onnx_sha256": metadata["onnx_sha256"],
    }
    save(model_dir / "onnx-parity.json", result)
    return result


class TaskExport(nn.Module):
    """ONNX needs a stable tuple of named outputs for the optional second head."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model.forward_tasks(images)


def benchmark(model_dir: Path) -> dict:
    """Measured CPU model-only latency; not clinical quality or end-to-end API latency."""
    import platform

    import onnxruntime as ort
    import psutil

    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    path = model_dir / "model.onnx"
    if file_sha256(path) != metadata["onnx_sha256"]:
        raise ValueError("Benchmark model hash mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    image = np.random.default_rng(42).normal(size=(1, 3, 224, 224)).astype(np.float32)
    for _ in range(5):
        session.run(None, {"images": image})
    samples = []
    for _ in range(30):
        start = time.perf_counter()
        session.run(None, {"images": image})
        samples.append((time.perf_counter() - start) * 1000)
    result = {
        "model_sha256": metadata["checkpoint_sha256"],
        "onnx_sha256": metadata["onnx_sha256"],
        "scope": "CPU model inference, synthetic tensor; excludes upload, network and Grad-CAM",
        "threads": 4,
        "samples": 30,
        "warmup": 5,
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "platform": platform.platform(),
        "onnxruntime": ort.__version__,
        "classification_quality": "NOT_EVALUATED",
        "process_rss_bytes": psutil.Process().memory_info().rss,
        "memory_scope": "Process RSS at measurement, not peak model-only allocation",
        "parameters": sum(p.numel() for p in load_model(model_dir)[0].parameters()),
        "model_bytes": path.stat().st_size,
        "throughput_images_per_second": 1000 / float(np.mean(samples)),
    }
    save(model_dir / "benchmark.json", result)
    return result
