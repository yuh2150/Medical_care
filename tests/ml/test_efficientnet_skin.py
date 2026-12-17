import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from medical_ai.ml.domain.models import ResolvedImage
from medical_ai.ml.infrastructure.efficientnet import EfficientNetSkin
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.reliability.evaluation import evaluate_classification
from medical_ai.ml.skin.data import assign_splits, file_sha256
from medical_ai.ml.skin.taxonomy import weighted_label as _weighted_label


def weighted_label(cell):
    return _weighted_label(cell)[0]


@pytest.fixture(scope="module")
def fixture_model(tmp_path_factory):
    root = tmp_path_factory.mktemp("efficientnet")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    labels = ["ECZEMA", "URTICARIA"]
    model = EfficientNetSkin(2)
    checkpoint = root / "model.pt"
    torch.save(
        {"state_dict": model.state_dict(), "class_labels": labels, "preprocessing_version": "scin-rgb224-v1"},
        checkpoint,
    )
    metadata = root / "metadata.json"
    metadata.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "architecture": "efficientnet_b0",
                "class_labels": labels,
                "image_size": [224, 224],
                "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                "checkpoint_sha256": file_sha256(checkpoint),
                "release_status": "RESEARCH_ONLY",
            }
        )
    )
    path = root / "fixture.png"
    Image.fromarray(np.random.default_rng(42).integers(0, 256, (224, 224, 3), dtype=np.uint8)).save(path)
    return root, checkpoint, metadata, ResolvedImage(str(path), None, path.name)


def test_research_predictor_strict_loads_once_and_always_abstains(fixture_model):
    _, checkpoint, metadata, image = fixture_model
    predictor = LocalSkinPredictor(checkpoint_path=str(checkpoint), metadata_path=str(metadata))
    assert predictor.load() is predictor.load()
    result = predictor.predict_image(image)
    assert result.status == "ABSTAINED" and result.abstained
    assert result.abstention_reason == "MODEL_NOT_QUALIFIED"
    assert result.calibrated_confidence is None
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert "model_uri" not in str(result.to_public_dict())
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: predictor.predict_image(image), range(4)))
    assert len({result.confidence for result in results}) == 1


@pytest.mark.parametrize("change", ["hash", "class_order", "release", "normalization", "architecture"])
def test_artifact_contract_rejects_tampering(fixture_model, tmp_path, change):
    _, checkpoint, metadata, _ = fixture_model
    value = json.loads(metadata.read_text())
    if change == "hash":
        value["checkpoint_sha256"] = "0" * 64
    elif change == "class_order":
        value["class_labels"].reverse()
    elif change == "release":
        value["release_status"] = "APPROVED"
    elif change == "normalization":
        value["normalization"]["mean"] = [0, 0, 0]
    else:
        value["architecture"] = "unknown"
    invalid = tmp_path / "metadata.json"
    invalid.write_text(json.dumps(value))
    predictor = LocalSkinPredictor(checkpoint_path=str(checkpoint), metadata_path=str(invalid))
    with pytest.raises(RuntimeError):
        predictor.load()


def test_onnx_export_matches_torch_and_rejects_tampered_onnx(fixture_model, tmp_path):
    import onnxruntime as ort

    _, checkpoint, metadata, image = fixture_model
    torch_predictor = LocalSkinPredictor(checkpoint_path=str(checkpoint), metadata_path=str(metadata))
    model = torch_predictor.load()
    onnx_path = tmp_path / "model.onnx"
    sample = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        (sample,),
        str(onnx_path),
        input_names=["images"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    value = json.loads(metadata.read_text())
    value["onnx_sha256"] = file_sha256(onnx_path)
    new_metadata = tmp_path / "metadata.json"
    new_metadata.write_text(json.dumps(value))
    runtime = LocalSkinPredictor(
        checkpoint_path=str(checkpoint), metadata_path=str(new_metadata), runtime="onnx", onnx_path=str(onnx_path)
    )
    result = runtime.predict_image(image)
    baseline = torch_predictor.predict_image(image)
    assert result.probabilities == pytest.approx(baseline.probabilities, abs=1e-5)
    assert result.abstained
    assert runtime._session.get_providers() == ["CPUExecutionProvider"]
    assert ort.__version__
    onnx_path.write_bytes(b"tampered")
    runtime.reload()
    with pytest.raises(RuntimeError, match="hash mismatch"):
        runtime.load()


@pytest.mark.parametrize("cell", ["{}", "not-json", "{'A':0.5,'B':0.5}", "{'A':-1}", "{'A':2}"])
def test_ambiguous_or_invalid_labels_are_not_invented(cell):
    assert weighted_label(cell) is None


def test_dermatologist_dominant_label_and_grouped_case_splits():
    assert weighted_label("{'Eczema':0.8,'Other':0.2}") == "ECZEMA"
    rows = [
        {
            "case_id": f"{label}-{i}",
            "label": label,
            "image_sha256": f"{label}-{i}",
            "pixel_sha256": f"{label}-{i}",
            "near_group": f"{label}-{i}",
        }
        for label in ("ECZEMA", "URTICARIA")
        for i in range(15)
    ]
    rows.append({**rows[0], "case_id": "duplicate-case"})
    frame = assign_splits(pd.DataFrame(rows))
    assert frame.groupby("image_sha256").split.nunique().max() == 1
    assert frame.groupby("case_id").split.nunique().max() == 1
    assert set(frame.split) == {"train", "val", "calibration", "test"}
    assert frame.equals(assign_splits(pd.DataFrame(rows)))
    shuffled = assign_splits(pd.DataFrame(rows).sample(frac=1, random_state=7))
    assert frame.set_index("case_id").split.to_dict() == shuffled.set_index("case_id").split.to_dict()
    rows[-1]["label"] = "URTICARIA"
    clean = assign_splits(pd.DataFrame(rows))
    assert "ECZEMA-0" not in set(clean.case_id)
    assert "duplicate-case" not in set(clean.case_id)


def test_binary_research_metrics_have_real_auc():
    metrics = evaluate_classification(np.array([[3, 0], [0, 3], [2, 0], [0, 2]]), np.array([0, 1, 0, 1]))
    assert metrics["macro_auroc_ovr"] == 1.0


def research_service(predictor):
    from medical_ai.ml.application.predict_image import PredictImage
    from medical_ai.ml.application.skin_analysis import TrustworthySkinAnalysis
    from medical_ai.ml.infrastructure.skin_artifacts import SkinArtifactStore

    items = {}

    def put(data, key, **_kwargs):
        items[f"s3://test/{key}"] = data
        return f"s3://test/{key}"

    store = SimpleNamespace(
        put_bytes=put,
        get_bytes=items.__getitem__,
        exists=items.__contains__,
        delete=lambda key: items.pop(key, None),
        uri_for_key=lambda key: f"s3://test/{key}",
    )
    resolver = PredictImage(predictor=predictor, object_store=store)
    return resolver, TrustworthySkinAnalysis(resolver=resolver, predictor=predictor, artifacts=SkinArtifactStore(store))


def test_real_research_classifier_preserves_abstention_through_agent_tool(fixture_model):
    from medical_ai.agents.domain.models import AgentRequest
    from medical_ai.agents.tools.ml_inference_tool import MlInferenceTool

    _, checkpoint, metadata, image = fixture_model
    predictor = LocalSkinPredictor(checkpoint_path=str(checkpoint), metadata_path=str(metadata))
    resolver, service = research_service(predictor)
    result = MlInferenceTool(resolver, skin_analysis_service=service).execute(
        AgentRequest(
            message="Inspect this synthetic fixture",
            image_uri=image.local_path,
            tenant_id="research-test",
            roles={"admin"},
            scopes={"ml:infer"},
        )
    )
    assert result.data["status"] == "ABSTAINED"
    assert result.data["requires_review"]
    assert result.data["prediction"]["abstention_reason"] == "MODEL_NOT_QUALIFIED"
    assert result.data["prediction"]["calibrated_confidence"] is None
    assert "model_uri" not in str(result.data)
    assert "severity" not in result.data


def test_image_quality_rejects_blank_input_before_model_loading(fixture_model, tmp_path):
    from medical_ai.ml.domain.models import ImageInput

    _, _, metadata, _ = fixture_model
    predictor = LocalSkinPredictor(checkpoint_path=str(tmp_path / "missing.pt"), metadata_path=str(metadata))
    path = tmp_path / "blank.png"
    Image.new("RGB", (224, 224), "white").save(path)
    _, service = research_service(predictor)
    result = service.analyze(tenant_id="test", image=ImageInput.from_local_path(str(path)))
    assert result.status == "INVALID_IMAGE" and result.prediction is None
    assert not predictor.status()["loaded"]
