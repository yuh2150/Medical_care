"""SKIN22 synthetic contracts only; no fixture is clinical dataset evidence."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from medical_ai.ml.domain.models import ResolvedImage
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.skin.data import file_sha256, save, validate_manifest
from medical_ai.ml.skin.pipeline import SkinImages, export_onnx, train
from medical_ai.ml.skin.skin22 import prepare
from medical_ai.ml.skin.taxonomy import SKIN22_CLASSES, skin22_mapping
from tests.ml.test_skin_agent import picture, setup


@pytest.fixture
def source22(tmp_path):
    source = tmp_path / "source"
    provenance = tmp_path / "provenance"
    rng = np.random.default_rng(95)
    for label in SKIN22_CLASSES:
        for split, count in [("train", 8), ("test", 2)]:
            folder = source / split / label
            folder.mkdir(parents=True)
            for i in range(count):
                Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(folder / f"{i}.png")
    save(provenance / "kaggle-metadata.json", {"licenseName": "CC0: Public Domain", "scope": "SYNTHETIC_CONTRACT"})
    save(
        provenance / "provenance.json",
        {
            "dataset": "SKIN22",
            "version": 6,
            "source_root": str(source.resolve()),
            "license_declared": "CC0: Public Domain",
            "metadata_sha256": file_sha256(provenance / "kaggle-metadata.json"),
            "label_provenance": "UNIT_TEST_NOT_REAL_DATA",
        },
    )
    return source, provenance


def test_original_mapping_is_ordered_bilingual_and_never_ood():
    rows = skin22_mapping()
    assert len(rows) == 22 and [r["class_id"] for r in rows] == list(range(22))
    assert [r["label"] for r in rows] == list(SKIN22_CLASSES)
    assert all(row["name_vi"] and row["name_en"] for row in rows)
    assert rows[17]["label"] == "Unknown_Normal"


def test_prepare_is_group_disjoint_and_does_not_invent_patients(source22, tmp_path):
    source, provenance = source22
    result = prepare(source, tmp_path / "prepared", provenance=provenance, minimum_images=8)
    assert result["status"] == "VALIDATED" and result["images"] == 220
    frame, _ = validate_manifest(tmp_path / "prepared")
    assert "patient_id" not in frame and frame.groupby("group_id").split.nunique().max() == 1
    assert frame[frame.official_split == "TEST"].split.eq("test").all()
    val = SkinImages(frame[frame.split == "val"], list(SKIN22_CLASSES))
    assert torch.equal(val[0][0], val[0][0])
    mapping = tmp_path / "prepared/class_mapping.json"
    mapping.write_text("{}")
    with pytest.raises(ValueError, match="mapping"):
        validate_manifest(tmp_path / "prepared")


def test_duplicates_and_conflicts_are_quarantined_without_deleting_originals(source22, tmp_path):
    import shutil

    source, provenance = source22
    shutil.copyfile(source / "train/Acne/0.png", source / "test/Acne/0.png")
    shutil.copyfile(source / "train/Eczema/0.png", source / "train/SkinCancer/0.png")
    result = prepare(source, tmp_path / "prepared", provenance=provenance, minimum_images=6)
    assert result["cross_holdout_groups"] == 1 and result["conflicting_near_groups"] == 1
    frame, _ = validate_manifest(tmp_path / "prepared")
    assert not ((frame.label == "Acne") & frame.relative_image_path.eq("train/Acne/0.png")).any()
    assert len(list(source.rglob("*.png"))) == 220


def test_small_training_checkpoint_and_agent_context_contract(source22, tmp_path):
    source, provenance = source22
    dataset = tmp_path / "prepared"
    prepare(source, dataset, provenance=provenance, minimum_images=8)
    cfg = yaml.safe_load(Path("configs/skin22.yaml").read_text(encoding="utf-8"))
    cfg["training"].update(pretrained=False, smoke_steps=1, cpu_threads=2)
    cfg["mlflow"]["enabled"] = False
    model = tmp_path / "model"
    receipt = train(dataset, model, cfg, smoke=True)
    assert receipt["steps"] == 1 and receipt["history"][0]["stage"] == "head" and not receipt["test_used"]
    assert (model / "training-curves.png").is_file()
    metadata = json.loads((model / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["class_mapping"] == skin22_mapping() and metadata["schema_version"] == 3
    assert export_onnx(model)["passed"]
    predictor = LocalSkinPredictor(checkpoint_path=str(model / "model.pt"), metadata_path=str(model / "metadata.json"))
    image = ResolvedImage(str(source / "test/Eczema/0.png"), None, "0.png")
    prediction = predictor.predict_image(image)
    assert len(prediction.class_details) == 22 and prediction.calibrated_confidence is None and prediction.abstained
    for method in ["gradcam", "gradcam++"]:
        components = predictor.explain_components(image, method=method)
        assert set(components) == {"original", "heatmap", "overlay"}
        assert all(png.startswith(b"\x89PNG") for png in components.values())
    app, store, _, calls = setup((None, model, None, None), runtime="onnx")
    with TestClient(app) as client:
        response = client.post(
            "/v1/agents/skin-analysis",
            files={"files": ("a.png", picture(), "image/png")},
            data={
                "skin_context": json.dumps({"age_group": "adult", "symptoms": ["itching"], "duration": "2 days"}),
                "xai_method": "none",
                "top_k": "22",
            },
        )
    assert response.status_code == 200, response.text
    analysis = response.json()["skin_analysis"]
    entry = analysis["images"][0]
    assert len(entry["top_predictions"]) == 22 and all(
        "class_id" in item and "name_vi" in item for item in entry["top_predictions"]
    )
    assert analysis["user_context_supplied"] and entry["explanation_status"] == "EXPLANATION_UNAVAILABLE"
    assert all("itching" in message for _, message in calls) and not store.items
    with TestClient(app) as client:
        bad = client.post(
            "/v1/agents/skin-analysis",
            files={"files": ("a.png", picture(), "image/png")},
            data={"skin_context": '{"invented_age": 30}'},
        )
    assert bad.status_code == 422 and not store.items


def test_optional_history_is_bounded_and_emergency_guard_reads_it():
    from pydantic import ValidationError

    from medical_ai.agents.domain.models import AgentRequest
    from medical_ai.agents.domain.skin_context import SkinContext
    from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine

    with pytest.raises(ValidationError):
        SkinContext(symptoms=["x" * 1000] * 3)
    request = AgentRequest(
        message="Skin research image", skin_context=SkinContext(symptoms=["chest pain and difficulty breathing"])
    )
    assert ClinicalPolicyEngine().preflight(request) == "emergency"


def test_topk_metrics_have_known_expected_values():
    from medical_ai.ml.skin.metrics import classification

    logits = np.zeros((4, 22))
    for row in range(4):
        logits[row, :6] = [6, 5, 4, 3, 2, 1]
    result = classification(logits, np.array([0, 2, 4, 6]), list(SKIN22_CLASSES))
    assert result["accuracy"] == 0.25
    assert result["top_3_accuracy"] == 0.5 and result["top_5_accuracy"] == 0.75
    assert result["weighted_f1"] >= 0


def test_temperature_fitting_still_requires_each_class_twice():
    from medical_ai.ml.reliability.calibration import calibration_metrics, fit_temperature

    logits = np.zeros((6, 3))
    labels = np.array([0, 0, 0, 0, 1, 2])
    with pytest.raises(ValueError, match="every class"):
        fit_temperature(logits, labels)
    assert calibration_metrics(logits, labels)["ece"] >= 0


def test_full_training_needs_hash_bound_rights_and_taxonomy_review(tmp_path):
    from medical_ai.ml.skin.gates import config_hash, require_training_review

    receipt = {"manifest_sha256": "a" * 64, "taxonomy_reviewed": False, "rights_review_required": True}
    save(tmp_path / "validation.json", receipt)
    smoke = tmp_path / "unit-smoke.json"
    save(
        smoke,
        {
            "scope": "PIPELINE_SMOKE_NOT_QUALIFICATION",
            "manifest_sha256": receipt["manifest_sha256"],
            "config_sha256": config_hash({}),
            "steps": 2,
        },
    )
    approval = {
        "approved": True,
        "reviewed_by": "UNIT_TEST_NOT_ACTUAL_APPROVAL",
        "reviewed_at": "fixture",
        "config_sha256": config_hash({}),
        "manifest_sha256": receipt["manifest_sha256"],
        "validation_sha256": file_sha256(tmp_path / "validation.json"),
        "smoke_training_receipt": str(smoke),
        "smoke_training_sha256": file_sha256(smoke),
    }
    path = tmp_path / "unit-approval.json"
    for taxonomy, rights in [(False, False), (True, False), (False, True)]:
        save(path, {**approval, "taxonomy_reviewed": taxonomy, "upstream_rights_reviewed": rights})
        with pytest.raises(PermissionError):
            require_training_review(tmp_path, receipt, {}, path)
    save(path, {**approval, "taxonomy_reviewed": True, "upstream_rights_reviewed": True})
    require_training_review(tmp_path, receipt, {}, path)
    with pytest.raises(PermissionError):
        require_training_review(tmp_path, receipt, {"changed": True}, path)


def test_audit_reconciles_exclusion_reasons_without_changing_manifest(source22, tmp_path):
    import shutil

    from medical_ai.ml.skin.skin22 import audit

    source, provenance = source22
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8)).save(source / "train/Warts/0.png")
    shutil.copyfile(source / "train/Acne/0.png", source / "test/Acne/0.png")
    shutil.copyfile(source / "train/Eczema/0.png", source / "train/SkinCancer/0.png")
    dataset = tmp_path / "audited"
    prepared = prepare(source, dataset, provenance=provenance, minimum_images=6)
    before = file_sha256(dataset / "manifest.csv")
    report = audit(dataset, tmp_path / "audit-report", workers=2)
    reasons = report["primary_exclusion_reasons"]
    assert reasons["LOW_RESOLUTION"] == 1 and reasons["TRAIN_TEST_DUPLICATE_OVERLAP"] == 1
    assert reasons["NEAR_DUPLICATE_LABEL_CONFLICT"] == 2
    assert report["retained_images"] == prepared["images"] == 216
    assert sum(reasons.values()) == report["excluded_images"] == 4
    assert all(value == 0 for value in report["prepared_cross_split_groups"].values())
    assert file_sha256(dataset / "manifest.csv") == before


def test_skin22_full_review_binds_actual_audit_and_rights_files(tmp_path):
    from medical_ai.ml.skin.gates import config_hash, require_training_review

    receipt = {
        "dataset": "SKIN22",
        "images": 42,
        "manifest_sha256": "b" * 64,
        "taxonomy_reviewed": False,
        "rights_review_required": True,
    }
    save(tmp_path / "validation.json", receipt)
    smoke = tmp_path / "unit-smoke.json"
    save(
        smoke,
        {
            "scope": "PIPELINE_SMOKE_NOT_QUALIFICATION",
            "manifest_sha256": receipt["manifest_sha256"],
            "config_sha256": config_hash({}),
            "steps": 2,
        },
    )
    rights = tmp_path / "unit-rights.txt"
    rights.write_text("UNIT CONTRACT FIXTURE - NOT PUBLISHER PERMISSION")
    audit = tmp_path / "unit-audit.json"
    save(
        audit,
        {
            "scope": "SOURCE_TO_FROZEN_MANIFEST_AUDIT",
            "manifest_sha256": receipt["manifest_sha256"],
            "validation_sha256": file_sha256(tmp_path / "validation.json"),
            "retained_images": 42,
            "prepared_cross_split_groups": {
                key: 0 for key in ("image_sha256", "pixel_sha256", "near_group", "group_id")
            },
        },
    )
    decision = {
        "approved": True,
        "reviewed_by": "UNIT_FIXTURE",
        "reviewed_at": "unit",
        "taxonomy_reviewed": True,
        "upstream_rights_reviewed": True,
        "dataset_audit_reviewed": True,
        "config_sha256": config_hash({}),
        "manifest_sha256": receipt["manifest_sha256"],
        "validation_sha256": file_sha256(tmp_path / "validation.json"),
        "smoke_training_receipt": str(smoke),
        "smoke_training_sha256": file_sha256(smoke),
        "data_rights_evidence": str(rights),
        "data_rights_sha256": file_sha256(rights),
        "audit_receipt": str(audit),
        "audit_sha256": file_sha256(audit),
    }
    review = tmp_path / "unit-review.json"
    save(review, decision)
    require_training_review(tmp_path, receipt, {}, review)
    save(review, {**decision, "dataset_audit_reviewed": False})
    with pytest.raises(PermissionError, match="audit"):
        require_training_review(tmp_path, receipt, {}, review)
    save(review, decision)
    rights.write_text("changed after review")
    with pytest.raises(PermissionError, match="evidence"):
        require_training_review(tmp_path, receipt, {}, review)


def test_runtime_preprocessing_matches_training_for_non_square_native_image(tmp_path):
    import pandas as pd

    from medical_ai.ml.infrastructure.image_preprocessing import transform

    path = tmp_path / "native.png"
    pixels = np.random.default_rng(7).integers(0, 256, (173, 319, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    training = SkinImages(pd.DataFrame([{"image_path": str(path), "label": "Acne"}]), list(SKIN22_CLASSES))[0][0]
    inference, visual = LocalSkinPredictor._tensor(str(path), transform())
    assert torch.equal(training, inference[0]) and visual.size == (224, 224)
