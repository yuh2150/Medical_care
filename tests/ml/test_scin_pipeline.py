from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from medical_ai.ml.skin.data import assign_splits, validate_manifest
from medical_ai.ml.skin.pipeline import calibrate, evaluate, export_onnx, train
from medical_ai.ml.skin.taxonomy import TARGETS, weighted_label


@pytest.mark.parametrize(
    "cell,expected",
    [
        ("{'Acne': 1.0}", "ACNE_VULGARIS"),
        ("{'Rosacea': 1.0}", "ROSACEA"),
        ("{'Eczema': 0.5, 'Urticaria': 0.5}", None),
        ("{'Eczema': 0.6, 'Tinea': 0.4}", None),
        ("{'RASH': 1.0}", None),
        ("{'HAIR_LOSS': 1.0}", None),
        ("{'Tinea Versicolor': 1.0}", None),
        ("{'Eczema': True}", None),
        ("{}", None),
        ("invalid", None),
    ],
)
def test_taxonomy_never_invents_diseases_from_broad_or_ambiguous_labels(cell, expected):
    assert weighted_label(cell)[0] == expected
    assert len(TARGETS) == 15


def test_case_and_duplicate_clusters_are_disjoint_before_augmentation():
    records = []
    for label in ["ECZEMA", "URTICARIA"]:
        for i in range(20):
            for view in range(2):
                records.append(
                    {
                        "case_id": label + str(i),
                        "label": label,
                        "image_sha256": f"{label}-{i}-{view}",
                        "pixel_sha256": f"{label}-{i}-{view}",
                        "near_group": label + str(i),
                    }
                )
    frame = pd.DataFrame(records)
    frame.loc[frame.case_id == "ECZEMA1", "pixel_sha256"] = "shared"
    frame.loc[frame.case_id == "ECZEMA2", "pixel_sha256"] = "shared"
    split = assign_splits(frame)
    for key in ["case_id", "group_id", "pixel_sha256", "near_group"]:
        assert split.groupby(key).split.nunique().max() == 1
    assert set(split.split) == {"train", "val", "calibration", "test"}
    assert split.equals(assign_splits(frame))


def test_full_training_requires_explicit_execution_and_cannot_use_smoke_cohort(candidate, tmp_path):
    dataset, _, config, _ = candidate
    with pytest.raises(PermissionError):
        train(dataset, tmp_path / "forbidden", config)
    with pytest.raises(ValueError, match="smoke"):
        train(dataset, tmp_path / "forbidden", config, execute=True)


def test_manifest_changes_are_rejected(candidate, tmp_path):
    import shutil

    dataset, _, _, _ = candidate
    modified = tmp_path / "modified"
    shutil.copytree(dataset, modified)
    with (modified / "manifest.csv").open("a") as stream:
        stream.write("\nforged\n")
    with pytest.raises(ValueError, match="manifest"):
        validate_manifest(modified)


def test_actual_bounded_training_and_calibration_do_not_consume_test(candidate):
    dataset, model, _, receipt = candidate
    assert receipt["steps"] == 1 and receipt["test_used"] is False and receipt["calibration_used"] is False
    artifact = calibrate(dataset, model)
    assert artifact["fit_split"] == "calibration" and artifact["validation_count"] == 4
    assert artifact["temperature"] > 0
    report = evaluate(dataset, model)
    assert report["split"] == "val" and report["samples"] == 8
    assert report["quality_gate"]["passed"] is False  # Missing request latency cannot pass release.
    with pytest.raises(FileExistsError):
        evaluate(dataset, model)


def test_runtime_strict_mapping_calibrated_scores_and_real_gradcam(candidate):
    from medical_ai.ml.domain.models import ResolvedImage
    from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor

    dataset, model, _, _ = candidate
    predictor = LocalSkinPredictor(
        checkpoint_path=str(model / "model.pt"),
        metadata_path=str(model / "metadata.json"),
        calibration_path=str(model / "calibration.json"),
    )
    row = pd.read_csv(dataset / "manifest.csv").iloc[0]
    image = ResolvedImage(local_path=row.image_path, source_uri="synthetic-fixture", filename="fixture.png")
    result = predictor.predict_image(image)
    assert result.abstained and result.status == "ABSTAINED"
    assert set(result.probabilities) == {"ECZEMA", "URTICARIA"}
    assert result.calibration_status == "CALIBRATED" and result.calibrated_confidence is not None
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    png = predictor.explain_image(image)
    assert png.startswith(b"\x89PNG")


def test_onnx_parity_and_metadata_binding(candidate):
    from medical_ai.ml.domain.models import ResolvedImage
    from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor

    dataset, model, _, _ = candidate
    result = export_onnx(model)
    assert result["passed"] and max(result["max_absolute_errors"]) < 1e-4
    predictor = LocalSkinPredictor(
        checkpoint_path=str(model / "model.pt"),
        metadata_path=str(model / "metadata.json"),
        calibration_path=str(model / "calibration.json"),
        runtime="onnx",
        onnx_path=str(model / "model.onnx"),
    )
    path = pd.read_csv(dataset / "manifest.csv").iloc[0].image_path
    result = predictor.predict_image(ResolvedImage(local_path=path, source_uri="fixture", filename="fixture.png"))
    assert result.abstained


def test_rtx_configuration_is_bounded_and_reproducible():
    config = yaml.safe_load(Path("configs/skin_scin.yaml").read_text())
    assert config["training"]["batch_size"] == 32 and config["training"]["num_workers"] == 4
    assert config["training"]["amp"] and config["release"]["automatic_promotion"] is False


def test_skin_runtime_rejects_validation_fitted_calibration(candidate, tmp_path):
    from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
    from medical_ai.ml.reliability.artifacts import finalize_artifact

    dataset, model, _, _ = candidate
    if not (model / "calibration.json").exists():
        calibrate(dataset, model)
    payload = json.loads((model / "calibration.json").read_text())
    payload["fit_split"] = "validation"
    artifact = tmp_path / "wrong-split.json"
    artifact.write_text(json.dumps(finalize_artifact(payload)))
    predictor = LocalSkinPredictor(
        checkpoint_path=str(model / "model.pt"),
        metadata_path=str(model / "metadata.json"),
        calibration_path=str(artifact),
    )
    with pytest.raises(RuntimeError, match="Calibration provenance"):
        predictor.load()


def _partition_source():
    return pd.DataFrame(
        [
            {
                "case_id": f"{label}-{i}",
                "label": label,
                "image_sha256": f"bytes-{label}-{i}-{j}",
                "pixel_sha256": f"pixels-{label}-{i}-{j}",
                "near_group": f"near-{label}-{i}-{j}",
            }
            for label in ("ECZEMA", "URTICARIA")
            for i in range(20)
            for j in range(2)
        ]
    )


def test_complete_reproducible_disjoint_case_partitions():
    first = assign_splits(_partition_source()).sort_values(["case_id", "image_sha256"]).reset_index(drop=True)
    second = (
        assign_splits(_partition_source().sample(frac=1, random_state=17))
        .sort_values(["case_id", "image_sha256"])
        .reset_index(drop=True)
    )
    assert first.equals(second)
    assert len(first) == len(_partition_source())
    assert set(first.split) == {"train", "val", "calibration", "test"}
    for field in ("case_id", "group_id", "image_sha256", "pixel_sha256", "near_group"):
        assert first.groupby(field).split.nunique().max() == 1


@pytest.mark.parametrize("problem", ["missing", "blank", "taxonomy", "hash_conflict"])
def test_reject_unverifiable_or_conflicting_source(problem):
    frame = _partition_source()
    if problem == "hash_conflict":
        frame["image_sha256"] = "same-conflicting-content"
        assert assign_splits(frame).empty
        return
    if problem == "missing":
        frame.loc[0, "case_id"] = None
    elif problem == "blank":
        frame.loc[0, "case_id"] = " "
    else:
        frame.loc[0, "label"] = "invented-disease"
    with pytest.raises(ValueError):
        assign_splits(frame)
