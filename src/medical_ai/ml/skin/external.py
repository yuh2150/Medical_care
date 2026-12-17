"""Explicit external cohort evaluation; no test-driven threshold or taxonomy fitting."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from medical_ai.ml.reliability.artifacts import CalibrationArtifact
from medical_ai.ml.reliability.calibration import probabilities

from .data import save, validate_manifest
from .metrics import evaluate_predictions, ood_report, reliability_diagram
from .pipeline import SkinImages, load_model, logits_for


def evaluate_external(reference: Path, dataset: Path, model_dir: Path, *, ood=False, consume_test=False):
    internal, reference_receipt = validate_manifest(reference)
    frame, receipt = validate_manifest(dataset)
    model, metadata = load_model(model_dir)
    if metadata["training_manifest_sha256"] != reference_receipt["manifest_sha256"]:
        raise ValueError("Reference dataset does not match model training provenance")
    if receipt["manifest_sha256"] == reference_receipt["manifest_sha256"]:
        raise ValueError("External cohort must be distinct")
    for column in ("image_sha256", "pixel_sha256"):
        if set(internal[column]) & set(frame[column]):
            raise ValueError("External dataset overlaps reference images")
    calibration = CalibrationArtifact.load(model_dir / "calibration.json")
    from medical_ai.ml.infrastructure.image_preprocessing import PREPROCESSING_VERSION, preprocessing_hash

    if (
        calibration.fit_split != "calibration"
        or calibration.validation_manifest_sha256 != reference_receipt["manifest_sha256"]
        or not calibration.compatible(
            model_sha256=metadata["checkpoint_sha256"],
            preprocessing_sha256=preprocessing_hash(metadata),
            preprocessing_version=PREPROCESSING_VERSION,
            class_labels=metadata["class_labels"],
        )
    ):
        raise ValueError("External evaluation calibration mismatch")
    split = "test" if consume_test else "val"
    selected = frame[frame.split == split].reset_index(drop=True)
    output = model_dir / f"external-{'ood' if ood else 'classification'}-{receipt['manifest_sha256'][:12]}-{split}.json"
    if output.exists():
        raise FileExistsError("External evaluation receipt already exists")
    classes = metadata["class_labels"]
    if ood:
        if receipt.get("ood_scope_reviewed") is not True:
            raise PermissionError("External OOD scope requires expert review, not inferred label mismatch")

        # Image loader only uses labels as indices; all real external labels remain in the receipt.
        def scores(sub):
            sub = sub.copy()
            sub["label"] = classes[0]
            logits, _ = logits_for(model, DataLoader(SkinImages(sub, classes), batch_size=16), torch.device("cpu"))
            return probabilities(logits, calibration.temperature).max(1)

        result = ood_report(
            scores(internal[internal.split == "calibration"]),
            scores(internal[internal.split == split]),
            scores(selected),
        )
    else:
        if not set(selected.label).issubset(classes) or receipt.get("taxonomy_reviewed") is not True:
            raise PermissionError("External labels require a reviewed mapping into the model taxonomy")
        logits, _ = logits_for(model, DataLoader(SkinImages(selected, classes), batch_size=16), torch.device("cpu"))
        result = evaluate_predictions(selected, logits, classes, temperature=calibration.temperature)
        reliability_diagram(
            logits,
            selected.label.map({x: i for i, x in enumerate(classes)}).to_numpy(),
            output.with_suffix(".png"),
            calibration.temperature,
        )
    result.update(
        model_sha256=metadata["checkpoint_sha256"],
        external_manifest_sha256=receipt["manifest_sha256"],
        split=split,
        clinical_release="BLOCKED",
        near_duplicate_independence="REQUIRES_CROSS_SOURCE_REVIEW",
    )
    save(output, result)
    return result
