from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from medical_ai.api.api.inference import router
from medical_ai.api.dependencies.auth import get_auth_settings
from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.components.model_packager import ScinPyFuncModel
from medical_ai.ml.domain.models import ImageInput, ModelIdentity, PredictionResult, ResolvedImage
from medical_ai.ml.domain.skin_models import SkinAnalysisResult
from medical_ai.ml.infrastructure.mlflow_registry import MlflowModelResolver
from medical_ai.ml.infrastructure.pytorch_predictor import MlflowPyfuncPredictor


def image_bytes() -> bytes:
    image = Image.new("RGB", (12, 12), color="red")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class MemoryStore:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}

    def put_bytes(self, data: bytes, key: str, *, content_type: str | None = None) -> str:
        uri = f"s3://medicalcare/{key}"
        self.items[uri] = data
        return uri

    def get_bytes(self, uri: str) -> bytes:
        return self.items[uri]


class RecordingPredictor:
    def __init__(self) -> None:
        self.paths: list[str] = []

    def predict_image(self, image: ResolvedImage, *, request_id: str | None = None) -> PredictionResult:
        from pathlib import Path

        assert Path(image.local_path).exists()
        self.paths.append(image.local_path)
        return PredictionResult(
            predicted_class="ECZEMA",
            confidence=0.9,
            probabilities={"ECZEMA": 0.9, "URTICARIA": 0.1},
            model=ModelIdentity(
                name="scin-efficientnet-b0", uri="models:/scin-efficientnet-b0@champion", version="7", alias="champion"
            ),
            request_id=request_id,
        )


def test_predict_image_supports_image_bytes_and_audit_metadata():
    predictor = RecordingPredictor()
    result = PredictImage(predictor=predictor, object_store=MemoryStore()).execute(
        ImageInput.from_bytes(image_bytes(), filename="lesion.png"), request_id="req-1"
    )
    assert result.predicted_class == "ECZEMA"
    assert result.model.version == "7"
    assert result.request_id == "req-1"


def test_predict_image_resolves_object_storage_uri_before_model_execution():
    store = MemoryStore()
    uri = store.put_bytes(image_bytes(), "predict/a.png", content_type="image/png")
    predictor = RecordingPredictor()
    PredictImage(predictor=predictor, object_store=store).execute(ImageInput.from_object_uri(uri))
    assert predictor.paths
    assert not predictor.paths[0].startswith("s3://")


def test_predict_image_rejects_invalid_image_bytes():
    with pytest.raises(ValueError, match="Invalid or unsupported"):
        PredictImage(predictor=RecordingPredictor(), object_store=MemoryStore()).execute(
            ImageInput.from_bytes(b"not an image", filename="bad.png")
        )


def test_mlflow_result_normalization_returns_probabilities_and_model_audit_data():
    raw = pd.DataFrame([{"pred_label": "ECZEMA", "prob_ECZEMA": 0.8, "prob_URTICARIA": 0.2}])
    result = MlflowPyfuncPredictor._normalize_result(
        raw,
        identity=ModelIdentity(
            name="scin-efficientnet-b0", uri="models:/scin-efficientnet-b0@champion", version="12", alias="champion"
        ),
        request_id="req-2",
        duration_ms=4.0,
    )
    assert result.predicted_class == "ECZEMA"
    assert result.confidence == 0.8
    assert result.probabilities == {"ECZEMA": 0.8, "URTICARIA": 0.2}
    assert result.model.version == "12"


def test_pyfunc_uses_efficientnet_tensor_logits(tmp_path):
    image_path = tmp_path / "fixture.png"
    image_path.write_bytes(image_bytes())
    pyfunc = ScinPyFuncModel()
    pyfunc._image_loader = Image
    pyfunc.transforms = lambda _: torch.zeros(3, 2, 2)
    pyfunc.class_labels = ["URTICARIA", "ECZEMA"]

    class Model:
        def eval(self):
            return self

        def __call__(self, tensor):
            return torch.tensor([[0.0, 2.0]])

    pyfunc.model = Model()
    output = pyfunc.predict(None, pd.DataFrame({"image_path": [str(image_path)]}))
    assert output.loc[0, "pred_label"] == "ECZEMA"
    assert output.loc[0, "prob_ECZEMA"] > output.loc[0, "prob_URTICARIA"]


def test_explicit_model_uri_resolves_without_a_second_registry():
    identity = MlflowModelResolver().resolve(
        model_uri="runs:/run-123/pyfunc_model", model_name="scin-efficientnet-b0", model_alias="champion"
    )
    assert identity.uri == "runs:/run-123/pyfunc_model"
    assert identity.alias == "champion"


def test_predictor_reuses_cached_model_for_same_resolved_identity():
    identity = ModelIdentity(name="scin-efficientnet-b0", uri="runs:/run-1/model", version="1", alias="champion")

    class Resolver:
        def resolve(self, **kwargs):
            return identity

    predictor = MlflowPyfuncPredictor(resolver=Resolver())
    cached = object()
    predictor._model = cached
    predictor._identity = identity
    assert predictor.load() is cached


def test_api_predict_route_uses_predict_image_application_service(monkeypatch):
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    get_auth_settings.cache_clear()
    store = MemoryStore()
    app = FastAPI()
    app.state.container = SimpleNamespace(
        object_store=store,
        predict_image=PredictImage(predictor=RecordingPredictor(), object_store=store),
    )
    app.include_router(router)
    response = TestClient(app).post("/v1/predict", files={"file": ("lesion.png", image_bytes(), "image/png")})
    assert response.status_code == 200
    assert response.json()["predicted_class"] == "ECZEMA"
    get_auth_settings.cache_clear()


def test_api_predict_returns_opaque_ids_and_no_internal_model_uri(monkeypatch):
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    get_auth_settings.cache_clear()
    store = MemoryStore()
    prediction = PredictionResult(
        predicted_class="ECZEMA",
        confidence=0.8,
        raw_model_score=0.8,
        status="ABSTAINED",
        abstained=True,
        calibration_status="CALIBRATION_UNAVAILABLE",
        model=ModelIdentity(
            name="scin-efficientnet-b0",
            uri="D:/private/model_best.pt",
            version="hash-prefix",
        ),
    )

    class SkinService:
        @staticmethod
        def analyze(**_kwargs):
            return SkinAnalysisResult(
                inference_id="opaque-inference",
                status="ABSTAINED",
                prediction=prediction,
                gradcam_artifact_id="a" * 32,
                explanation_status="AVAILABLE",
                requires_review=True,
                warnings=("not a diagnosis",),
            )

    app = FastAPI()
    app.state.container = SimpleNamespace(
        object_store=store,
        predict_image=PredictImage(predictor=RecordingPredictor(), object_store=store),
        skin_analysis_service=SkinService(),
    )
    app.include_router(router)
    response = TestClient(app).post(
        "/v1/predict",
        files={"file": ("lesion.png", image_bytes(), "image/png")},
    )
    payload = response.json()
    assert response.status_code == 200
    assert payload["input_uri"].startswith("image:")
    assert payload["status"] == "ABSTAINED"
    assert payload["calibrated_confidence"] is None
    assert "model_uri" not in str(payload)
    get_auth_settings.cache_clear()


def test_mlflow_normalization_preserves_skin_research_abstention():
    from medical_ai.ml.infrastructure.pytorch_predictor import MlflowPyfuncPredictor

    result = MlflowPyfuncPredictor._normalize_result(
        {
            "pred_label": "ECZEMA",
            "pred_confidence": 0.8,
            "prob_ECZEMA": 0.8,
            "status": "ABSTAINED",
            "calibration_status": "CALIBRATION_UNAVAILABLE",
        },
        identity=ModelIdentity(name="scin-efficientnet-b0", uri="research-only"),
        request_id="contract",
        duration_ms=1,
    )
    assert result.status == "ABSTAINED" and result.abstained
    assert result.calibrated_confidence is None
    assert result.abstention_reasons == ("MODEL_NOT_QUALIFIED",)
