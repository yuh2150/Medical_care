"""Small operator actions using the shared model, preprocessing and validation contracts."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from medical_ai.ml.domain.models import ResolvedImage
from medical_ai.ml.infrastructure.efficientnet import SkinCNN
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor

from .data import image_facts, save, validate_manifest
from .pipeline import SkinImages


def predict(model: Path, image: Path, output: Path, *, top_k=3, xai="none"):
    if output.exists():
        raise FileExistsError("Use a fresh prediction output")
    image_facts(image)
    predictor = LocalSkinPredictor(
        checkpoint_path=str(model / "model.pt"),
        metadata_path=str(model / "metadata.json"),
        calibration_path=str(model / "calibration.json"),
        runtime="onnx" if (model / "model.onnx").is_file() else "torch",
        onnx_path=str(model / "model.onnx"),
    )
    resolved = ResolvedImage(str(image), None, image.name)
    prediction = predictor.predict_image(resolved)
    result = prediction.to_public_dict()
    details = {row["label"]: row for row in prediction.class_details}
    result["top_predictions"] = [
        {
            "class": label,
            **details.get(label, {}),
            "calibrated_confidence": score if prediction.calibrated_confidence is not None else None,
            "raw_model_score": score if prediction.calibrated_confidence is None else None,
        }
        for label, score in sorted(prediction.probabilities.items(), key=lambda x: -x[1])[:top_k]
    ]
    result["explanation_status"] = "DISABLED"
    if xai != "none":
        try:
            components = predictor.explain_components(resolved, method=xai)
            for name, png in components.items():
                path = output.parent / f"{output.stem}-{xai}-{name}.png"
                if path.exists():
                    raise FileExistsError("Never overwrite explanation history")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(png)
            result["explanation_status"] = "AVAILABLE"
        except RuntimeError:
            result["explanation_status"] = "EXPLANATION_UNAVAILABLE"
    result["xai_method"] = xai
    save(output, result)
    return result


def overfit(dataset: Path, output: Path, config: dict) -> dict:
    if output.exists():
        raise FileExistsError("Keep overfit evidence immutable")
    frame, receipt = validate_manifest(dataset)
    import os
    from contextlib import nullcontext

    mlflow = None
    context = nullcontext(None)
    if config.get("mlflow", {}).get("enabled"):
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment"])
        context = mlflow.start_run(run_name="skin22-small-batch-overfit")
    with context as run:
        if mlflow is not None:
            from .gates import config_hash

            mlflow.log_params(
                {
                    "config_sha256": config_hash(config),
                    "manifest_sha256": receipt["manifest_sha256"],
                    "scope": "FOUR_IMAGE_FROZEN_FEATURE_HEAD_CAPACITY_ONLY",
                }
            )
            mlflow.set_tags({"clinical_release": "BLOCKED", "test_used": "false"})
        torch.manual_seed(int(config.get("seed", 42)))
        torch.set_num_threads(4)
        selected = frame[frame.split == "train"].drop_duplicates("group_id").groupby("label", sort=True).head(1).head(4)
        images, labels = next(iter(DataLoader(SkinImages(selected, receipt["classes"]), batch_size=4)))
        model = SkinCNN(len(receipt["classes"]), pretrained=bool(config["training"].get("pretrained", True))).eval()
        with torch.no_grad():
            features = model.backbone(images)
        optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.01, weight_decay=0)
        history = []
        for step in range(100):
            optimizer.zero_grad(set_to_none=True)
            logits = model.head(features)
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite overfit loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.head.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            if mlflow is not None and step % 10 == 0:
                mlflow.log_metrics({"loss": float(loss.detach()), "gradient_norm": float(norm)}, step=step)
            history.append(float(loss.detach()))
        with torch.no_grad():
            accuracy = float((model.head(features).argmax(1) == labels).float().mean())
        result = {
            "scope": "FOUR_IMAGE_FROZEN_PRETRAINED_FEATURE_HEAD_CAPACITY_ONLY",
            "images": len(labels),
            "steps": 100,
            "accuracy": accuracy,
            "loss_initial": history[0],
            "loss_final": history[-1],
            "loss_history": history,
            "passed": accuracy >= 0.95 and history[-1] < history[0],
            "test_used": False,
            "manifest_sha256": receipt["manifest_sha256"],
            "clinical_release": "BLOCKED",
        }
        save(output, result)
        if not result["passed"]:
            raise RuntimeError("Small-batch overfit gate failed; inspect preprocessing/mapping/optimizer")
        if mlflow is not None:
            result["mlflow_run_id"] = run.info.run_id
            save(output, result)
            mlflow.log_metrics({"accuracy": accuracy, "loss_initial": history[0], "loss_final": history[-1]})
            mlflow.log_artifact(str(output))
        return result


def profile_batches(output: Path, config: dict) -> dict:
    """Synthetic compute/memory profiling only; never train on unapproved medical images."""
    import gc
    import os
    import time
    from contextlib import nullcontext

    if output.exists():
        raise FileExistsError("Keep profiling receipts immutable")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(int(config["training"].get("cpu_threads", 4)))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA batch profiling requires the configured GPU")
    if config.get("architecture") != "efficientnet_b0":
        raise ValueError("This profile is scoped to the existing EfficientNet-B0")
    mlflow = None
    if config.get("mlflow", {}).get("enabled"):
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment"])
    results = []

    def measure(batch):
        torch.manual_seed(42)
        torch.cuda.empty_cache()
        free_start, total = torch.cuda.mem_get_info()
        model = SkinCNN(22, pretrained=False).cuda().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda")
        images = torch.randn(batch, 3, 224, 224, device="cuda")
        targets = torch.arange(batch, device="cuda") % 22
        torch.cuda.reset_peak_memory_stats()
        warmups = 0

        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(images)
                loss = torch.nn.functional.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite batch profile loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            return float(loss.detach()), float(norm.detach()), scaler.get_scale() >= before

        for _ in range(8):
            loss, norm, updated = step()
            warmups += 1
            if warmups >= 3 and updated and np.isfinite(norm):
                break
        elapsed = []
        norms = []
        losses = []
        valid = []
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss, norm, updated = step()
            torch.cuda.synchronize()
            elapsed.append(time.perf_counter() - start)
            norms.append(norm)
            losses.append(loss)
            valid.append(updated)
        free_end, _ = torch.cuda.mem_get_info()
        margin = max(2 * 1024**3, int(total * 0.2))
        return {
            "batch_size": batch,
            "scope": "SYNTHETIC_FULL_BACKBONE_AMP_ADAMW_COMPUTE_ONLY",
            "warmup_steps": warmups,
            "timed_steps": len(elapsed),
            "optimizer_updates": sum(valid),
            "finite_loss_and_gradients": bool(np.isfinite(losses).all() and np.isfinite(norms).all() and all(valid)),
            "images_per_second": batch / float(np.median(elapsed)),
            "median_step_ms": float(np.median(elapsed)) * 1000,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "free_before_bytes": free_start,
            "free_after_bytes": free_end,
            "required_headroom_bytes": margin,
            "headroom_passed": free_end >= margin,
            "device_total_bytes": total,
            "gradient_norm_max": max(norms) if np.isfinite(norms).all() else None,
        }

    for batch in (32, 48, 64):
        context = mlflow.start_run(run_name=f"skin22-synthetic-batch-{batch}") if mlflow else nullcontext(None)
        try:
            with context as run:
                if mlflow:
                    mlflow.log_params(
                        {
                            "batch_size": batch,
                            "architecture": "efficientnet_b0",
                            "input_size": 224,
                            "amp": True,
                            "source": "SYNTHETIC_TENSORS_NOT_MEDICAL_IMAGES",
                        }
                    )
                    mlflow.set_tags(
                        {"clinical_release": "BLOCKED", "scope": "COMPUTE_PROFILE_NOT_TRAINING_QUALIFICATION"}
                    )
                measured = measure(batch)
                measured["status"] = "MEASURED"
                measured["mlflow_run_id"] = run.info.run_id if run else None
                if mlflow:
                    mlflow.log_metrics(
                        {
                            key: measured[key]
                            for key in (
                                "images_per_second",
                                "median_step_ms",
                                "peak_allocated_bytes",
                                "peak_reserved_bytes",
                                "optimizer_updates",
                            )
                        }
                    )
                    mlflow.log_dict(measured, "batch-profile.json")
                results.append(measured)
        except torch.cuda.OutOfMemoryError:
            results.append(
                {
                    "batch_size": batch,
                    "status": "CUDA_OOM",
                    "finite_loss_and_gradients": False,
                    "headroom_passed": False,
                }
            )
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    eligible = [
        row
        for row in results
        if row["status"] == "MEASURED" and row["finite_loss_and_gradients"] and row["headroom_passed"]
    ]
    best = max(eligible, key=lambda row: row["images_per_second"]) if eligible else None
    result = {
        "scope": "SYNTHETIC_BATCH_PROFILE_NOT_DATASET_OR_CLINICAL_EVALUATION",
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "results": results,
        "recommended_batch_size": best["batch_size"] if best else None,
        "deterministic_algorithms": True,
        "dataloader_throughput": "NOT_PROFILED",
        "full_training_performed": False,
        "clinical_release": "BLOCKED",
    }
    save(output, result)
    return result
