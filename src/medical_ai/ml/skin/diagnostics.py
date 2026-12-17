"""Frozen validation error and attribution diagnostics, without training or threshold fitting."""

from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from medical_ai.ml.infrastructure.image_preprocessing import PREPROCESSING_VERSION, preprocessing_hash
from medical_ai.ml.reliability.artifacts import CalibrationArtifact
from medical_ai.ml.reliability.calibration import probabilities

from .data import file_sha256, save, validate_manifest
from .explain import explain
from .metrics import classification, training_curves
from .pipeline import SkinImages, load_model, logits_for


def confidence_errors(scores, targets):
    correct = scores.argmax(1) == targets
    result = {}
    for threshold in (0.9, 0.98):
        selected = scores.max(1) > threshold
        count, errors = int(selected.sum()), int((selected & ~correct).sum())
        result[str(threshold)] = {"samples": count, "errors": errors, "error_rate": errors / count if count else None}
    return result


def attribution_probe(model, tensor, original, target, output, temperature):
    parts = explain(model, tensor, original, target_index=target)
    for name, data in parts.items():
        (output / f"{name}.png").write_bytes(data)
    heat = np.asarray(Image.open(BytesIO(parts["heatmap"])), dtype=float)
    h, w = heat.shape
    border = np.ones((h, w), dtype=bool)
    border[h // 10 : h - h // 10, w // 10 : w - w // 10] = False
    count = max(1, int(heat.size * 0.2))
    top = np.argsort(heat.ravel())[-count:]
    generator = np.random.default_rng(42)

    def score(masked):
        with torch.inference_mode():
            return float(torch.softmax(model(masked) / temperature, 1)[0, target])

    reference = score(tensor)
    deltas = []
    for indices in [top, *[generator.choice(heat.size, count, replace=False) for _ in range(3)]]:
        masked = tensor.clone()
        # Zero in normalized coordinates is the ImageNet channel mean, not black pixels.
        masked.flatten(2)[:, :, torch.as_tensor(indices.copy())] = 0
        deltas.append(reference - score(masked))
    return {
        "target_confidence": reference,
        "cam_border_mass_fraction": float(heat[border].sum() / heat.sum()),
        "border_area_fraction": float(border.mean()),
        "top20_deletion_confidence_drop": deltas[0],
        "random20_deletion_mean_drop": float(np.mean(deltas[1:])),
        "scope": "PERTURBATION_PROXY_NOT_LESION_LOCALIZATION_OR_CAUSAL_PROOF; deletion can be out-of-distribution",
    }


def diagnose(dataset: Path, model_dir: Path, output: Path, config: dict, *, max_images=6):
    import json

    import mlflow

    if output.exists():
        raise FileExistsError("Retain diagnostic evidence; use a fresh output")
    if not 1 <= max_images <= 12:
        raise ValueError("Attribution review is bounded to 1-12 images")
    frame, receipt = validate_manifest(dataset)
    model, metadata = load_model(model_dir)
    assert metadata["training_manifest_sha256"] == receipt["manifest_sha256"]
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
        raise ValueError("Separate provenance-bound calibration required")
    key = "patient_id" if "patient_id" in frame else "case_id"
    validation = frame[frame.split == "val"].reset_index(drop=True)
    assert set(validation[key]).isdisjoint(frame[frame.split == "calibration"][key])
    output.mkdir(parents=True)
    torch.set_num_threads(int(config["training"].get("cpu_threads", 4)))
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    with mlflow.start_run(run_name="skin22-generalization-diagnostics") as run:
        mlflow.set_tags(
            {"scope": "FROZEN_VAL_DIAGNOSTICS_NO_FITTING", "test_used": "false", "clinical_release": "BLOCKED"}
        )
        print("Scoring validation only; calibration unchanged, TEST unused", flush=True)
        labels = metadata["class_labels"]
        logits, targets = logits_for(
            model, DataLoader(SkinImages(validation, labels), batch_size=32), torch.device("cpu")
        )
        scores = probabilities(logits, calibration.temperature)
        report = classification(logits, targets, labels, calibration.temperature)
        from sklearn.metrics import average_precision_score

        report["per_class_ap"] = {
            name: float(average_precision_score(targets == i, scores[:, i])) for i, name in enumerate(labels)
        }
        report["macro_ap"] = float(np.mean(list(report["per_class_ap"].values())))
        rows = validation[["image_path", "label", key]].copy()
        rows["predicted_label"] = [labels[i] for i in scores.argmax(1)]
        rows["calibrated_confidence"] = scores.max(1)
        rows["correct"] = scores.argmax(1) == targets
        rows["entropy"] = -(scores * np.log(np.clip(scores, 1e-12, 1))).sum(1)
        errors = rows[~rows.correct].sort_values("calibrated_confidence", ascending=False)
        errors.to_csv(output / "validation-errors.csv", index=False)
        probes = []
        # One high-confidence error per source class prevents a single class dominating review.
        selected = errors.groupby("label", sort=False).head(1).head(max_images)
        for index, row in selected.iterrows():
            print(f"Attribution diagnostic: {row.label} -> {row.predicted_label}", flush=True)
            tensor = SkinImages(validation.iloc[[index]], labels)[0][0].unsqueeze(0)
            original = Image.open(row.image_path).convert("RGB")
            from PIL import ImageOps

            original = ImageOps.exif_transpose(original).resize((224, 224), Image.Resampling.BILINEAR)
            directory = output / f"error-{index}"
            directory.mkdir()
            try:
                probe = attribution_probe(
                    model, tensor, original, labels.index(row.predicted_label), directory, calibration.temperature
                )
                probes.append(
                    {"row": int(index), "source_label": row.label, "prediction": row.predicted_label, **probe}
                )
            except RuntimeError as exc:
                probes.append({"row": int(index), "status": "ATTRIBUTION_UNAVAILABLE", "reason": str(exc)})
        training = json.loads((model_dir / "training.json").read_text(encoding="utf-8"))
        training_curves(training["history"], output / "learning-curves.png")
        result = {
            "scope": "FROZEN_VALIDATION_DIAGNOSTICS_NOT_NEW_MODEL",
            "model_sha256": file_sha256(model_dir / "model.pt"),
            "manifest_sha256": receipt["manifest_sha256"],
            "runtime": {"torch": str(torch.__version__)},
            "validation_images": len(validation),
            "metrics": report,
            "confidence_errors": confidence_errors(scores, targets),
            "attribution_probes": probes,
            "calibration_fit_split": "calibration",
            "calibration_evaluated_on": "val",
            "patient_independence": "NOT_ESTABLISHED_WITHOUT_SOURCE_PATIENT_IDS",
            "label_noise_background_bias_domain_shift": "HYPOTHESES_REQUIRING_SOURCE_AND_CLINICAL_REVIEW; no lesion masks/site labels available",
            "test_used": False,
            "clinical_release": "BLOCKED",
            "mlflow_run_id": run.info.run_id,
        }
        save(output / "diagnostics.json", result)
        mlflow.log_metrics({"validation_macro_f1": report["macro_f1"], "validation_accuracy": report["accuracy"]})
        mlflow.log_artifacts(str(output))
        return result
