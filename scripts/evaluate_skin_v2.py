"""Bind real predictions/calibration/test evidence to the newly trained checkpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from transformers import ViTConfig, ViTForImageClassification

from medical_ai.ml.domain.models import ResolvedImage
from medical_ai.ml.infrastructure.local_vit import LocalVitSkinPredictor
from medical_ai.ml.reliability.artifacts import finalize_artifact
from medical_ai.ml.reliability.calibration import calibration_metrics, fit_temperature, probabilities
from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256
from medical_ai.ml.reliability.evaluation import evaluate_classification, selective_risk
from medical_ai.ml.reliability.manifest_relocation import matches_training_audit
from scripts.project_status import record_task

ROOT = Path("artifacts/skin_v2")


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


@torch.inference_mode()
def logits_for(model, paths: list[str], transform, *, device="cuda", batch_size=16, progress=None) -> np.ndarray:
    if batch_size < 1 or not paths:
        raise ValueError("Nonempty image paths and a positive batch size are required")
    values = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                batch.append(transform(image.convert("RGB")))
        outputs = model(pixel_values=torch.stack(batch).to(device)).logits
        values.append(outputs.float().cpu().numpy())
        if progress is not None:
            progress(min(start + batch_size, len(paths)), len(paths))
    return np.concatenate(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=ROOT / "training")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    args = parser.parse_args()
    torch.set_num_threads(4)
    dataset, training, output = ROOT / "dataset", args.training_dir, args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Evaluation evidence is immutable; use a new output version")
    output.mkdir(parents=True, exist_ok=True)
    audit = audit_manifests(dataset)
    receipt = json.loads((training / "training_provenance.json").read_text())
    checkpoint = training / "model_best.pt"
    model_hash = file_sha256(checkpoint)
    if not receipt["training_complete"] or receipt["old_skin_checkpoint_used"] or not audit["calibration_eligible"]:
        raise ValueError("Fresh training and leakage-free data evidence required")
    if model_hash != receipt["model_sha256"] or not matches_training_audit(dataset, receipt["dataset"], current=audit):
        raise ValueError("Checkpoint or manifests changed since training")
    acceptance = [
        "Validation-only temperature fit",
        "Test logits from the new checkpoint and exact manifest order",
        "No test tuning",
        "All original quality thresholds retained and reported",
    ]
    record_task("skin_calibration_evaluation", "IN_PROGRESS", acceptance=acceptance)
    metadata_path = training / "inference_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    labels = metadata["class_labels"]
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=metadata["normalization"]["mean"], std=metadata["normalization"]["std"]),
        ]
    )
    model = ViTForImageClassification(ViTConfig(num_labels=len(labels)))
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    model.to("cuda").eval()
    predictions = {}
    for split in ("val", "test"):
        frame = pd.read_csv(dataset / split / "manifest.csv")
        logits = logits_for(model, frame.image_path.tolist(), transform)
        targets = np.array([labels.index(value) for value in frame.dx])
        np.savez_compressed(
            output / f"{split}_logits.npz",
            logits=logits,
            labels=targets,
            image_ids=frame.image_id.to_numpy(dtype=str),
            model_sha256=model_hash,
            manifest_sha256=audit["splits"][split]["manifest_sha256"],
        )
        predictions[split] = (logits, targets)
    val_logits, val_labels = predictions["val"]
    test_logits, test_labels = predictions["test"]
    temperature = fit_temperature(val_logits, val_labels)
    before = calibration_metrics(val_logits, val_labels)
    after = calibration_metrics(val_logits, val_labels, temperature=temperature)
    calibration = finalize_artifact(
        {
            "schema_version": 1,
            "artifact_type": "temperature_scaling",
            "artifact_version": "skin-v2-calibration-v1",
            "model_sha256": model_hash,
            "preprocessing_sha256": file_sha256(metadata_path),
            "preprocessing_version": "imagenet-224-v1",
            "class_labels": labels,
            "temperature": temperature,
            "fit_split": "validation",
            "leakage_check_passed": True,
            "validation_manifest_sha256": audit["splits"]["val"]["manifest_sha256"],
            "validation_count": len(val_labels),
            "validation_metrics": {
                "ece_before": before["ece"],
                "ece_after": after["ece"],
                "brier_before": before["brier"],
                "brier_after": after["brier"],
            },
        }
    )
    save(output / "calibration-v1.json", calibration)
    classification = evaluate_classification(test_logits, test_labels, temperature=temperature)
    test_metrics = calibration_metrics(test_logits, test_labels, temperature=temperature)
    test_metrics.update(classification)
    test_metrics["accuracy"] = float((test_logits.argmax(axis=1) == test_labels).mean())
    report = {
        "model_sha256": model_hash,
        "dataset_audit": audit,
        "validation_before": before,
        "validation_after": after,
        "temperature": temperature,
        "independent_test": test_metrics,
        "selective_risk": selective_risk(probabilities(test_logits, temperature), test_labels),
        "test_tuning": False,
        "prior_test_evaluation_disclosure": "The four-epoch candidate was previously scored on this same held-out split. Standard20 budget comes from pre-existing config; its selection uses validation only. This is not a new external clinical validation cohort.",
    }
    save(output / "evaluation_report.json", report)
    record_task(
        "skin_calibration_evaluation",
        "COMPLETED",
        acceptance=acceptance,
        evidence=[
            str(output / name)
            for name in ("calibration-v1.json", "evaluation_report.json", "val_logits.npz", "test_logits.npz")
        ],
        details={"temperature": temperature, "independent_test": test_metrics, "release_gate": "PENDING"},
    )
    ood_manifest_path = ROOT / "ood_digits/manifest.json"
    ood_criteria = [
        "Frozen threshold selected without test data",
        "External validation/test cohorts disjoint",
        "Required modality coverage and independent review before runtime promotion",
    ]
    if ood_manifest_path.exists():
        manifest = json.loads(ood_manifest_path.read_text())
        ood_report = {
            "model_sha256": model_hash,
            "scope": manifest["scope"],
            "manifest_sha256": file_sha256(ood_manifest_path),
            "external_ood_validated": False,
        }
        threshold = float(np.quantile(probabilities(val_logits, temperature).max(axis=1), 0.05))
        from sklearn.metrics import roc_auc_score

        for split in ("val", "test"):
            rows = [row for row in manifest["records"] if row["split"] == split]
            ood_logits = logits_for(model, [row["path"] for row in rows], transform)
            out_scores = probabilities(ood_logits, temperature).max(axis=1)
            in_scores = probabilities(predictions[split][0], temperature).max(axis=1)
            np.savez_compressed(
                output / f"ood_{split}_scores.npz",
                in_scores=in_scores,
                out_scores=out_scores,
                model_sha256=model_hash,
                ood_manifest_sha256=file_sha256(ood_manifest_path),
            )
            ood_report[split] = {
                "threshold": threshold,
                "in_count": len(in_scores),
                "ood_count": len(out_scores),
                "auroc": float(
                    roc_auc_score(
                        np.r_[np.ones(len(in_scores)), np.zeros(len(out_scores))], np.r_[in_scores, out_scores]
                    )
                ),
                "tpr": float((in_scores >= threshold).mean()),
                "fpr": float((out_scores >= threshold).mean()),
            }
        save(output / "ood_evaluation.json", ood_report)
        record_task(
            "skin_ood",
            "BLOCKED",
            acceptance=ood_criteria,
            evidence=[str(output / "ood_evaluation.json"), str(ood_manifest_path)],
            details=ood_report,
            blockers=[
                "Only handwritten-digit modality available; clinical/smartphone/corrupted cohorts and independent review missing"
            ],
        )
    del model
    torch.cuda.empty_cache()
    runtime = LocalVitSkinPredictor(
        checkpoint_path=str(checkpoint),
        metadata_path=str(metadata_path),
        calibration_path=str(output / "calibration-v1.json"),
    )
    sample = pd.read_csv(dataset / "test/manifest.csv").iloc[0]
    image = ResolvedImage(local_path=sample.image_path, source_uri=None, filename=Path(sample.image_path).name)
    prediction = runtime.predict_image(image)
    heatmap = runtime.explain_image(image)
    (output / "gradcam-new-checkpoint.png").write_bytes(heatmap)
    # Warm up once, then use the original 30-measurement latency protocol.
    timings = [runtime.predict_image(image).duration_ms for _ in range(30)]
    runtime_report = {
        "prediction": asdict(prediction),
        "gradcam_bytes": len(heatmap),
        "gradcam_sha256": file_sha256(output / "gradcam-new-checkpoint.png"),
        "latency_ms_mean": float(np.mean(timings)),
        "latency_ms_p95": float(np.quantile(timings, 0.95)),
        "model_sha256": model_hash,
        "old_checkpoint_used": False,
        "gradcam_faithfulness": "NOT_VALIDATED; successful gradient overlay only",
    }
    save(output / "runtime_evidence.json", runtime_report)
    record_task(
        "skin_inference_gradcam",
        "COMPLETED",
        acceptance=["Real inference and finite Grad-CAM using new checkpoint", "ABSTAINED preserved"],
        evidence=[str(output / "runtime_evidence.json"), str(output / "gradcam-new-checkpoint.png")],
        details={"model_sha256": model_hash, "status": prediction.status},
    )
    thresholds = json.loads(Path("configs/skin_v2_acceptance.json").read_text())
    checks = []
    for key, metric in (
        ("min_accuracy", "accuracy"),
        ("min_macro_f1", "macro_f1"),
        ("min_macro_recall", "balanced_accuracy"),
        ("min_auc", "macro_auroc_ovr"),
        ("max_ece", "ece"),
        ("max_latency_ms", "latency_ms_mean"),
    ):
        value = runtime_report[metric] if metric.startswith("latency") else test_metrics[metric]
        passed = value >= thresholds[key] if key.startswith("min_") else value <= thresholds[key]
        checks.append({"name": key, "value": value, "threshold": thresholds[key], "passed": bool(passed)})
    quality = {
        "passed": all(row["passed"] for row in checks),
        "checks": checks,
        "thresholds_sha256": file_sha256("configs/skin_v2_acceptance.json"),
        "model_sha256": model_hash,
        "production_release": "BLOCKED",
        "ood_validated": False,
    }
    save(output / "quality_gate.json", quality)
    record_task(
        "skin_release",
        "BLOCKED",
        acceptance=["All original quality checks pass", "OOD coverage and review complete"],
        evidence=[str(output / "quality_gate.json")],
        details=quality,
        blockers=["OOD validation incomplete"] + ([] if quality["passed"] else ["Model quality gate failed"]),
    )
    print(json.dumps({"test": test_metrics, "quality_gate": quality, "runtime_status": prediction.status}), flush=True)


if __name__ == "__main__":
    main()
