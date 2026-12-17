"""Synthetic contract fixtures only. These tests are NOT PASSION training or qualification evidence."""

import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from medical_ai.ml.domain.models import ResolvedImage
from medical_ai.ml.infrastructure.efficientnet import ARCHITECTURES, SkinCNN
from medical_ai.ml.infrastructure.image_preprocessing import NORMALIZATION, PREPROCESSING_VERSION
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.skin.data import file_sha256, save, validate_manifest
from medical_ai.ml.skin.gates import config_hash, require_training_review
from medical_ai.ml.skin.metrics import binary_metrics, evaluate_predictions, ood_report
from medical_ai.ml.skin.passion import acquire_archive, metadata, prepare
from medical_ai.ml.skin.pipeline import export_onnx, masked_binary_loss
from medical_ai.ml.skin.taxonomy import PASSION_CLASSES, validate_taxonomy


@pytest.fixture
def contract_source(tmp_path):
    source = tmp_path / "unit-contract-source"
    (source / "images").mkdir(parents=True)
    labels, splits = [], []
    rng = np.random.default_rng(123)
    for group in PASSION_CLASSES:
        for i in range(10):
            patient = f"{group}{i}"
            labels.append(
                {
                    "subject_id": patient,
                    "conditions_PASSION": group.title(),
                    "impetig": i % 2,
                    "age": 15 + i,
                    "fitzpatrick": 4,
                    "country": "CONTRACT_NOT_PATIENT_DATA",
                }
            )
            splits.append({"subject_id": patient, "Split": "TEST" if i >= 8 else "TRAIN"})
            for view in range(2):
                Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(
                    source / "images" / f"{patient}_{view}.png"
                )
    pd.DataFrame(labels).to_csv(source / "label.csv", index=False)
    pd.DataFrame(splits).to_csv(source / "PASSION_split.csv", index=False)
    (source / "LICENSE.md").write_text("UNIT CONTRACT FIXTURE, NOT A REAL DATASET LICENSE")
    save(
        source / "access.json",
        {
            "dataset": "PASSION",
            "dataset_version": "UNIT_CONTRACT_ONLY",
            "license_id": "PASSION_DATA_USE_PUBLIC_LICENSE",
            "license_sha256": file_sha256(source / "LICENSE.md"),
            "access_granted": True,
            "terms_accepted": True,
            "purpose": "noncommercial_research",
            "grant_reference": "unit test; NOT publisher permission",
            "reviewed_by": "test fixture",
            "taxonomy_reviewed": True,
        },
    )
    return source


def test_official_taxonomy_keeps_binary_condition_separate():
    validate_taxonomy(list(PASSION_CLASSES), "PASSION")
    with pytest.raises(ValueError):
        validate_taxonomy([*PASSION_CLASSES, "IMPETIGINIZED"], "PASSION")
    validate_taxonomy(["REVIEWED_A", "REVIEWED_B"], "DermaCon-IN")


def test_prepare_preserves_official_holdout_and_independent_patient_splits(contract_source, tmp_path):
    output = tmp_path / "prepared"
    receipt = prepare(contract_source, output, minimum_patients=8)
    assert receipt["status"] == "VALIDATED" and receipt["patients"] == 40 and receipt["images"] == 80
    frame, _ = validate_manifest(output)
    original = pd.read_csv(contract_source / "PASSION_split.csv")
    assert set(frame[frame.split == "test"].patient_id) == set(original[original.Split == "TEST"].subject_id)
    assert frame.groupby("patient_id").split.nunique().max() == 1
    assert frame.groupby("near_group").split.nunique().max() == 1
    assert set(frame.split) == {"train", "val", "calibration", "test"}


def test_cross_holdout_duplicate_is_rejected(contract_source, tmp_path):
    import shutil

    shutil.copyfile(contract_source / "images/ECZEMA0_0.png", contract_source / "images/ECZEMA8_0.png")
    with pytest.raises(ValueError, match="official holdout"):
        prepare(contract_source, tmp_path / "blocked", minimum_patients=8)


def test_orphan_annotations_remain_visible_and_block_acceptance(contract_source, tmp_path):
    path = contract_source / "PASSION_split.csv"
    frame = pd.read_csv(path)
    pd.concat([frame, pd.DataFrame([{"subject_id": "MISSING", "Split": "TEST"}])]).to_csv(path, index=False)
    _, audit = metadata(contract_source)
    assert audit["orphan_split_subjects"] == ["MISSING"]
    receipt = prepare(contract_source, tmp_path / "audit-only", minimum_patients=8)
    assert receipt["status"] == "BLOCKED" and not receipt["official_test_subjects_preserved"]


def test_missing_access_does_not_write_data(contract_source, tmp_path):
    (contract_source / "access.json").unlink()
    output = tmp_path / "blocked"
    with pytest.raises(FileNotFoundError):
        prepare(contract_source, output)
    assert not output.exists()


def test_archive_path_traversal_is_rejected_without_extraction(contract_source, tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../escape.png", b"bad")
    with pytest.raises(ValueError, match="Unsafe archive"):
        acquire_archive(archive, contract_source, tmp_path / "raw")
    assert not (tmp_path / "raw").exists() and not (tmp_path / "escape.png").exists()


def test_source_mutation_invalidates_manifest(contract_source, tmp_path):
    output = tmp_path / "prepared"
    prepare(contract_source, output, minimum_patients=8)
    with (contract_source / "label.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Source metadata changed"):
        validate_manifest(output)


@pytest.mark.parametrize(
    ("field", "value"),
    [("official_split", "VALIDATION"), ("impetiginized", "2"), ("label", "UNREVIEWED"), ("patient_id", " 001")],
)
def test_extension_adapter_rejects_unreviewed_or_malformed_annotations(contract_source, tmp_path, field, value):
    import json

    receipt = json.loads((contract_source / "access.json").read_text())
    receipt.update(dataset="DermaCon-IN", license_id="CC-BY-NC-SA-4.0")
    save(contract_source / "access.json", receipt)
    save(contract_source / "mapping.json", {"reviewed": True, "reviewed_by": "fixture", "classes": ["A", "B"]})
    row = {"patient_id": "001", "case_id": "001", "label": "A", "image_path": "images/x.png", "official_split": "TRAIN"}
    row[field] = value
    pd.DataFrame([row]).to_csv(contract_source / "metadata.csv", index=False)
    with pytest.raises(ValueError):
        prepare(contract_source, tmp_path / "blocked-extension", dataset="DermaCon-IN")


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("binary_head", [False, True])
def test_three_backbones_and_optional_head_have_real_gradients(architecture, binary_head):
    torch.set_num_threads(2)
    model = SkinCNN(4, architecture=architecture, binary_head=binary_head, pretrained=False)
    values, binary = model.forward_tasks(torch.rand(2, 3, 96, 96))
    assert values.shape == (2, 4)
    loss = torch.nn.functional.cross_entropy(values, torch.tensor([0, 1]))
    if binary_head:
        assert binary.shape == (2,)
        loss = loss + masked_binary_loss(binary, torch.tensor([float("nan"), 1.0]))
    else:
        assert binary is None
    loss.backward()
    assert torch.isfinite(loss) and model.head[-1].weight.grad is not None


def test_missing_binary_labels_have_zero_loss_and_gradient():
    logits = torch.tensor([0.2, 0.3], requires_grad=True)
    loss = masked_binary_loss(logits, torch.tensor([float("nan"), float("nan")]))
    loss.backward()
    assert loss.item() == 0 and torch.equal(logits.grad, torch.zeros(2))
    with pytest.raises(ValueError):
        masked_binary_loss(logits, torch.tensor([2.0, 0.0]))


def test_binary_and_patient_metrics_do_not_inflate_view_counts():
    rows = []
    logits = []
    for i in range(8):
        for view in range(3):
            rows.append(
                {
                    "patient_id": f"P{i}",
                    "case_id": f"C{i}",
                    "label": PASSION_CLASSES[i % 4],
                    "impetiginized": float("nan") if i == 0 else i % 2,
                    "age": 20,
                    "skin_tone": 4,
                    "data_source": "contract",
                }
            )
            values = np.zeros(4)
            values[i % 4] = 3
            logits.append(values)
    result = evaluate_predictions(
        pd.DataFrame(rows),
        np.asarray(logits),
        list(PASSION_CLASSES),
        binary_logits=np.asarray([0.0] * len(rows)),
        bootstrap=20,
    )
    assert result["patient_count"] == 8 and result["patient_level"]["macro_f1"] == 1
    assert result["impetiginized_image_level"]["observed"] == 21
    assert result["impetiginized_patient_level"]["observed"] == 7
    assert result["bootstrap_patient_ci95"]["accuracy"] == {"low": 1.0, "high": 1.0}
    assert binary_metrics(np.array([1.0]), np.array([1.0]))["auroc"] is None


def test_ood_threshold_is_not_tuned_on_external_or_test_scores():
    cal = np.linspace(0.6, 0.9, 40)
    first = ood_report(cal, np.full(30, 0.8), np.full(30, 0.2))
    second = ood_report(cal, np.full(30, 0.95), np.full(30, 0.85))
    assert first["threshold"] == second["threshold"] == pytest.approx(np.quantile(cal, 0.05))
    assert first["clinical_validation"] == "NOT_ESTABLISHED"


def test_full_training_cannot_self_approve_or_use_stale_configuration(tmp_path):
    receipt = {"manifest_sha256": "a" * 64, "taxonomy_reviewed": True}
    with pytest.raises(PermissionError):
        require_training_review(tmp_path, receipt, {}, None)
    save(tmp_path / "validation.json", receipt)
    approval = tmp_path / "approval.json"
    save(
        approval,
        {
            "approved": True,
            "reviewed_by": "fixture",
            "reviewed_at": "test",
            "config_sha256": config_hash({"changed": True}),
        },
    )
    with pytest.raises(PermissionError):
        require_training_review(tmp_path, receipt, {}, approval)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_multitask_onnx_and_existing_runtime_keep_four_classes(architecture, tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = SkinCNN(4, architecture=architecture, binary_head=True).eval()
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "class_labels": list(PASSION_CLASSES),
            "preprocessing_version": PREPROCESSING_VERSION,
            "architecture": architecture,
            "binary_head": True,
        },
        checkpoint,
    )
    save(
        tmp_path / "metadata.json",
        {
            "schema_version": 2,
            "architecture": architecture,
            "binary_head": True,
            "dataset": "PASSION",
            "class_labels": list(PASSION_CLASSES),
            "image_size": [224, 224],
            "normalization": NORMALIZATION,
            "checkpoint_sha256": file_sha256(checkpoint),
            "release_status": "RESEARCH_ONLY",
            "training_manifest_sha256": "0" * 64,
        },
    )
    parity = export_onnx(tmp_path)
    assert parity["passed"] and len(parity["max_absolute_errors"]) == 6
    path = tmp_path / "image.png"
    Image.fromarray(np.random.default_rng(42).integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(path)
    predictor = LocalSkinPredictor(
        checkpoint_path=str(checkpoint),
        metadata_path=str(tmp_path / "metadata.json"),
        runtime="onnx",
        onnx_path=str(tmp_path / "model.onnx"),
    )
    result = predictor.predict_image(ResolvedImage(str(path), None, path.name))
    assert set(result.probabilities) == set(PASSION_CLASSES) and result.status == "ABSTAINED"
    assert result.auxiliary_predictions["impetiginized"]["calibrated_confidence"] is None
    assert predictor.status()["architecture"] == architecture
    explanation = predictor.explain_image(ResolvedImage(str(path), None, path.name), target_index=0)
    assert explanation.startswith(b"\x89PNG")
    if architecture == "efficientnet_b0":
        from fastapi.testclient import TestClient

        from tests.ml.test_skin_agent import picture, setup

        app, store, _, calls = setup((None, tmp_path, None, None))
        with TestClient(app) as client:
            response = client.post(
                "/v1/agents/skin-analysis",
                files=[("files", ("a.png", picture(1), "image/png")), ("files", ("b.png", picture(2), "image/png"))],
            )
        assert response.status_code == 200, response.text
        result = response.json()["skin_analysis"]
        assert len(result["images"]) == 2 and result["release"] == "BLOCKED" and result["requires_review"]
        for image in result["images"]:
            assert image["auxiliary_predictions"]["impetiginized"]["calibrated_confidence"] is None
            assert all(prediction["class"] in PASSION_CLASSES for prediction in image["top_predictions"])
        assert {name for name, _ in calls} == {"rag", "knowledge_graph_lookup"}
        assert not any("/agent-skin/" in uri for uri in store.items)
