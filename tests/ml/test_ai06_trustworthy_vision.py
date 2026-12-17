from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.application.skin_analysis import TrustworthySkinAnalysis
from medical_ai.ml.domain.models import ImageInput, ResolvedImage
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.infrastructure.skin_artifacts import SkinArtifactStore

CHECKPOINT = Path("artifacts/scin/model/model.pt")
METADATA = Path("artifacts/scin/model/metadata.json")
LABELS = {"ECZEMA", "URTICARIA"}


@pytest.fixture(scope="module", autouse=True)
def inference_artifacts(tmp_path_factory):
    """Real EfficientNet gradients on an untrained synthetic contract fixture, never clinical evidence."""
    global CHECKPOINT, METADATA
    from medical_ai.ml.infrastructure.efficientnet import EfficientNetSkin
    from medical_ai.ml.infrastructure.image_preprocessing import NORMALIZATION, PREPROCESSING_VERSION
    from medical_ai.ml.skin.data import file_sha256

    directory = tmp_path_factory.mktemp("synthetic-scin-fixture")
    original = CHECKPOINT, METADATA
    CHECKPOINT, METADATA = directory / "model.pt", directory / "metadata.json"
    torch.set_num_threads(2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261211)
        model = EfficientNetSkin(2)
        with torch.no_grad():
            model.head[-1].weight.abs_()
        torch.save(
            {
                "state_dict": model.state_dict(),
                "class_labels": sorted(LABELS),
                "preprocessing_version": PREPROCESSING_VERSION,
            },
            CHECKPOINT,
        )
    METADATA.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "architecture": "efficientnet_b0",
                "class_labels": sorted(LABELS),
                "image_size": [224, 224],
                "normalization": NORMALIZATION,
                "checkpoint_sha256": file_sha256(CHECKPOINT),
                "release_status": "RESEARCH_ONLY",
            }
        )
    )
    yield
    CHECKPOINT, METADATA = original


class MemoryObjectStore:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}

    def put_bytes(self, data: bytes, key: str, *, content_type: str | None = None) -> str:
        uri = f"s3://test/{key}"
        self.items[uri] = data
        return uri

    def get_bytes(self, uri: str) -> bytes:
        return self.items[uri]

    def exists(self, uri: str) -> bool:
        return uri in self.items

    def delete(self, uri: str) -> None:
        self.items.pop(uri, None)

    @staticmethod
    def uri_for_key(key: str) -> str:
        return f"s3://test/{key}"


def image_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    # Spatial texture gives the untrained fixture both positive and negative patch evidence.
    # A uniform field can legitimately have no positive Grad-CAM attribution after ReLU.
    row, column = np.indices((224, 224))
    pixels = np.stack(
        [(row * (channel + 1) + column * (channel + 3) + value) % 256 for channel, value in enumerate(color)], axis=-1
    ).astype(np.uint8)
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def predictor() -> LocalSkinPredictor:
    assert CHECKPOINT.is_file(), "The audited AI-06 checkpoint must be present"
    assert METADATA.is_file(), "The audited AI-06 inference metadata must be present"
    return LocalSkinPredictor(
        checkpoint_path=str(CHECKPOINT),
        metadata_path=str(METADATA),
    )


def test_checkpoint_inference_is_provenanced_and_abstains_without_trust_artifacts(
    predictor: LocalSkinPredictor,
    tmp_path: Path,
):
    path = tmp_path / "synthetic.png"
    path.write_bytes(image_bytes((120, 80, 60)))
    result = predictor.predict_image(ResolvedImage(str(path), None, path.name))

    assert result.predicted_class in LABELS
    assert set(result.probabilities) == LABELS
    assert sum(result.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert result.model_artifact_hash and len(result.model_artifact_hash) == 64
    assert result.model.version == result.model_artifact_hash[:16]
    assert result.preprocessing_version == "scin-rgb224-v1"
    assert result.status == "ABSTAINED" and result.abstained
    assert result.calibrated_confidence is None
    assert result.calibration_status == "CALIBRATION_UNAVAILABLE"
    assert result.abstention_reason == "MODEL_NOT_QUALIFIED"
    assert result.abstention_reasons == (
        "MODEL_NOT_QUALIFIED",
        "CALIBRATION_UNAVAILABLE",
        "OOD_NOT_VALIDATED",
        "REVIEW_REQUIRED",
    )


def test_real_gradcam_is_png_deterministic_and_input_sensitive(
    predictor: LocalSkinPredictor,
    tmp_path: Path,
):
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    first_path.write_bytes(image_bytes((120, 80, 60)))
    second_path.write_bytes(image_bytes((20, 150, 210)))
    first = ResolvedImage(str(first_path), None, first_path.name)
    second = ResolvedImage(str(second_path), None, second_path.name)

    heatmap_a = predictor.explain_image(first)
    heatmap_repeat = predictor.explain_image(first)
    heatmap_b = predictor.explain_image(second)

    assert heatmap_a == heatmap_repeat
    assert heatmap_a != heatmap_b
    with Image.open(BytesIO(heatmap_a)) as image:
        assert image.format == "PNG" and image.size == (224, 224)
        assert np.asarray(image).std() > 0


def test_class_mapping_and_preprocessing_contract_fail_closed(tmp_path: Path):
    metadata = json.loads(METADATA.read_text(encoding="utf-8"))
    metadata["image_size"] = [256, 256]
    invalid = tmp_path / "metadata.json"
    invalid.write_text(json.dumps(metadata), encoding="utf-8")
    runtime = LocalSkinPredictor(
        checkpoint_path=str(CHECKPOINT),
        metadata_path=str(invalid),
    )
    with pytest.raises(RuntimeError, match="contract mismatch"):
        runtime.load()


def test_checkpoint_output_dimension_mismatch_fails_closed(tmp_path: Path):
    invalid_checkpoint = tmp_path / "invalid.pt"
    torch.save({"state_dict": {}}, invalid_checkpoint)
    runtime = LocalSkinPredictor(
        checkpoint_path=str(invalid_checkpoint),
        metadata_path=str(METADATA),
    )
    with pytest.raises(RuntimeError, match="contract mismatch"):
        runtime.load()


def test_unverified_model_override_and_missing_artifact_are_rejected(tmp_path: Path):
    runtime = LocalSkinPredictor(
        checkpoint_path=str(CHECKPOINT),
        metadata_path=str(METADATA),
    )
    with pytest.raises(ValueError, match="Unverified skin overrides"):
        runtime.set_override(model_uri=str(tmp_path / "other.pt"), model_name=None, model_alias=None)
    missing = LocalSkinPredictor(
        checkpoint_path=str(tmp_path / "missing.pt"),
        metadata_path=str(METADATA),
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        missing.load()


def test_gradcam_artifact_is_tenant_bound_and_contains_no_checkpoint(
    predictor: LocalSkinPredictor,
):
    store = MemoryObjectStore()
    audit: list[dict] = []
    service = TrustworthySkinAnalysis(
        resolver=PredictImage(predictor=predictor, object_store=store),
        predictor=predictor,
        artifacts=SkinArtifactStore(store),
        audit_sink=audit.append,
    )
    result = service.analyze(
        tenant_id="tenant-a",
        image=ImageInput.from_bytes(
            image_bytes((120, 80, 60)),
            filename="synthetic.png",
            content_type="image/png",
        ),
        request_id="opaque-inference-id",
    )

    assert result.status == "ABSTAINED" and result.requires_review
    assert result.gradcam_artifact_id
    artifact = service.get_gradcam(
        tenant_id="tenant-a",
        artifact_id=result.gradcam_artifact_id,
    )
    assert artifact and artifact.startswith(b"\x89PNG")
    assert (
        service.get_gradcam(
            tenant_id="tenant-b",
            artifact_id=result.gradcam_artifact_id,
        )
        is None
    )
    assert b"classifier.weight" not in artifact
    assert any("not a diagnosis" in warning for warning in result.warnings)
    assert "model_uri" not in result.to_dict()["prediction"]["model"]
    assert audit and "tenant-a" not in str(audit[0])
    assert audit[0]["status"] == "ABSTAINED"
