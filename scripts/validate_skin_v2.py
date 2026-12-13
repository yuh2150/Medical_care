"""Read-only integrity audit and fresh CPU inference using frozen Skin v2 artifacts."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report

from medical_ai.ml.config.acceptance import load_acceptance
from medical_ai.ml.infrastructure.local_vit import LocalVitSkinPredictor
from medical_ai.ml.reliability.artifacts import CalibrationArtifact
from medical_ai.ml.reliability.calibration import calibration_metrics, probabilities
from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256
from medical_ai.ml.reliability.evaluation import evaluate_classification
from medical_ai.ml.reliability.manifest_relocation import matches_training_audit, verify_relocation
from scripts.evaluate_skin_v2 import logits_for, save

ROOT = Path("artifacts/skin_v2")


def near_pairs(hashes: list[int], splits: list[str]) -> list[tuple[int, int, int]]:
    """Exact Hamming <=2 candidate search; four bands guarantee candidate coverage."""
    bands = defaultdict(list)
    pairs = []
    for index, value in enumerate(hashes):
        candidates = set()
        for band in range(4):
            candidates.update(bands[band, (value >> (16 * band)) & 65535])
        for other in sorted(candidates):
            distance = (value ^ hashes[other]).bit_count()
            if splits[index] != splits[other] and distance <= 2:
                pairs.append((other, index, distance))
        for band in range(4):
            bands[band, (value >> (16 * band)) & 65535].append(index)
    return pairs


def cross_overlap(frame: pd.DataFrame, column: str) -> dict:
    return {
        f"{left}_{right}": len(set(frame.loc[frame.split == left, column])
                                  & set(frame.loc[frame.split == right, column]))
        for left, right in combinations(("train", "val", "test"), 2)
    }


def integrity(dataset: Path, output: Path) -> tuple[dict, dict]:
    audit = audit_manifests(dataset)
    verify_relocation(dataset)
    frames = {s: pd.read_csv(dataset / s / "manifest.csv", dtype=str, keep_default_na=False)
              for s in ("train", "val", "test")}
    frame = pd.concat([v.assign(split=k) for k, v in frames.items()], ignore_index=True)
    evidence = json.loads((dataset / "split_evidence.json").read_text())
    metadata_path = Path("artifacts/data_ingestion/raw/HAM10000_metadata.csv")
    metadata = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    metadata_ok = file_sha256(metadata_path) == evidence["source_metadata_sha256"]
    columns = list(metadata.columns)
    aligned = frame[columns].sort_values("image_id").reset_index(drop=True)
    source = metadata.sort_values("image_id").reset_index(drop=True)
    metadata_ok = metadata_ok and aligned.equals(source)
    sizes, modes, pixels, hashes = Counter(), Counter(), [], []
    for index, row in enumerate(frame.itertuples(index=False)):
        with Image.open(row.image_path) as image:
            image.load()
            sizes[str(image.size)] += 1
            modes[image.mode] += 1
            rgb = image.convert("RGB")
            pixels.append(sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest())
            gray = np.asarray(rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR))
            hashes.append(int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big"))
        if (index + 1) % 1000 == 0:
            print(f"Decoded {index + 1}/{len(frame)}", flush=True)
    frame["pixel_sha256"] = pixels
    overlaps = {col: cross_overlap(frame, col)
                for col in ("image_id", "lesion_id", "image_sha256", "pixel_sha256")}
    candidates = near_pairs(hashes, frame.split.tolist())
    candidate_rows = [{"left": frame.iloc[a][["image_id", "lesion_id", "dx", "split"]].to_dict(),
                       "right": frame.iloc[b][["image_id", "lesion_id", "dx", "split"]].to_dict(),
                       "hamming_distance": distance} for a, b, distance in candidates]
    save(output / "near_duplicates.json", {"method": "64-bit dHash, Hamming <=2; diagnostic only",
                                           "pairs": candidate_rows})
    distribution = pd.crosstab(frame.dx, frame.split).reindex(columns=["train", "val", "test"])
    distribution["total"] = distribution.sum(axis=1)
    distribution["percent"] = distribution.total / len(frame) * 100
    distribution.to_csv(output / "class_distribution.csv")
    missing_required = int((frame[["image_id", "lesion_id", "dx", "image_sha256"]] == "").any(axis=1).sum())
    passed = (metadata_ok and len(frame) == 10015 and not frame.image_id.duplicated().any()
              and not missing_required and audit["calibration_eligible"]
              and all(count == 0 for counts in overlaps.values() for count in counts.values()))
    result = {"status": "PASS" if passed else "FAIL", "dataset_audit": audit,
              "decoded_images": len(frame), "dimensions": dict(sizes), "modes": dict(modes),
              "metadata_matches_original": metadata_ok, "metadata_sha256": file_sha256(metadata_path),
              "missing_required_rows": missing_required,
              "duplicate_image_ids": int(frame.image_id.duplicated().sum()),
              "cross_split_overlap": overlaps,
              "near_duplicate_cross_split_pairs": len(candidates),
              "near_duplicate_review": "REVIEW_REQUIRED" if candidates else "NO_CANDIDATES",
              "class_distribution": distribution.to_dict(orient="index"),
              "majority_minority_ratio": float(distribution.total.max() / distribution.total.min()),
              "limitations": ["No patient identifiers: patient-level independence cannot be verified.",
                              "dHash candidates need visual review; not proof of clinical duplication."]}
    save(output / "integrity.json", result)
    if not passed:
        raise ValueError("Integrity failed; checkpoint evaluation blocked")
    return frames, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    dataset, training = ROOT / "dataset", ROOT / "training_standard20"
    calibration_path = ROOT / "evaluation_standard20/calibration-v1.json"
    protected = [training / "model_best.pt", training / "inference_metadata.json",
                 training / "training_provenance.json", calibration_path, dataset / "split_evidence.json",
                 dataset / "path_relocation.json", Path("configs/skin_v2_acceptance.json")]
    protected += [dataset / s / "manifest.csv" for s in ("train", "val", "test")]
    before = {str(p): file_sha256(p) for p in protected}
    save(output / "inputs.json", {"started_at": datetime.now(UTC).isoformat(),
                                  "sha256": before, "checkpoint_preselected": "training_standard20/model_best.pt",
                                  "selection": "Existing validation macro recall; no selection using this run's test",
                                  "test_previously_evaluated": True, "test_tuning": False,
                                  "calibration_refit": False, "torch": torch.__version__, "device": "cpu"})
    frames, audit = integrity(dataset, output)
    receipt = json.loads((training / "training_provenance.json").read_text())
    if (not receipt["training_complete"] or receipt["old_skin_checkpoint_used"]
            or receipt["model_sha256"] != before[str(training / "model_best.pt")]
            or not matches_training_audit(dataset, receipt["dataset"], current=audit)):
        raise ValueError("Checkpoint provenance mismatch")
    artifact = CalibrationArtifact.load(calibration_path)
    labels = json.loads((training / "inference_metadata.json").read_text())["class_labels"]
    if not artifact.compatible(model_sha256=receipt["model_sha256"],
                               preprocessing_sha256=before[str(training / "inference_metadata.json")],
                               preprocessing_version="imagenet-224-v1", class_labels=labels):
        raise ValueError("Frozen calibration mismatch")
    if (artifact.validation_manifest_sha256 != receipt["dataset"]["splits"]["val"]["manifest_sha256"]
            or artifact.validation_count != len(frames["val"])):
        raise ValueError("Frozen calibration validation cohort mismatch")
    torch.set_num_threads(4)
    predictor = LocalVitSkinPredictor(checkpoint_path=training / "model_best.pt",
                                     metadata_path=training / "inference_metadata.json")
    model, transform, loaded_labels, _ = predictor._load()
    assert loaded_labels == labels
    model.requires_grad_(False)
    results = {}
    for split in ("val", "test"):
        frame = frames[split]
        targets = np.array([labels.index(value) for value in frame.dx])
        started = time.perf_counter()

        def progress(done, total, current_split=split):
            print(f"{current_split}: {done}/{total}", flush=True)

        logits = logits_for(model, frame.image_path.tolist(), transform, device="cpu", progress=progress)
        elapsed = time.perf_counter() - started
        if logits.shape != (len(frame), len(labels)) or not np.isfinite(logits).all():
            raise ValueError("Invalid fresh logits")
        np.savez_compressed(output / f"{split}_predictions.npz", logits=logits, labels=targets,
                            image_ids=frame.image_id.to_numpy(dtype=str), model_sha256=receipt["model_sha256"],
                            manifest_sha256=audit["splits"][split]["manifest_sha256"])
        predictions = probabilities(logits, artifact.temperature).argmax(axis=1)
        results[split] = {"count": len(frame), "accuracy": float((predictions == targets).mean()),
                          **evaluate_classification(logits, targets, temperature=artifact.temperature),
                          "calibration": calibration_metrics(logits, targets, temperature=artifact.temperature),
                          "uncalibrated": calibration_metrics(logits, targets),
                          "class_report": classification_report(targets, predictions, labels=list(range(7)),
                                                                  target_names=labels, output_dict=True, zero_division=0),
                          "fresh_forward_seconds": elapsed}
        save(output / f"{split}_metrics.json", results[split])
    thresholds, thresholds_sha = load_acceptance()
    test = results["test"]
    checks = {}
    for key, value in (("min_accuracy", test["accuracy"]), ("min_macro_f1", test["macro_f1"]),
                       ("min_macro_recall", test["balanced_accuracy"]), ("min_auc", test["macro_auroc_ovr"]),
                       ("max_ece", test["calibration"]["ece"])):
        checks[key] = {"value": value, "threshold": thresholds[key],
                       "passed": value <= thresholds[key] if key.startswith("max") else value >= thresholds[key]}
    after = {str(p): file_sha256(p) for p in protected}
    save(output / "summary.json", {"evaluation_completed": True, "quality_checks": checks,
                                    "thresholds_sha256": thresholds_sha, "frozen_temperature": artifact.temperature,
                                    "protected_inputs_unchanged": before == after,
                                    "latency": "NOT_EVALUATED; batch throughput is not request latency",
                                    "ood": "NOT_EVALUATED", "production_release": "BLOCKED",
                                    "completed_at": datetime.now(UTC).isoformat()})
    if before != after:
        raise ValueError("Protected inputs changed")
    print(json.dumps({"completed": True, "quality_checks": checks}), flush=True)


if __name__ == "__main__":
    main()
