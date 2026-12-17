from __future__ import annotations

import json
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from medical_ai.agents.application.run_agent import RunAgent
from medical_ai.agents.domain.models import AgentRequest, ToolResult
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.tools.calling import ValidatedToolCalling
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.agents.tools.skin_disease_analysis import SkinDiseaseAnalysisTool
from medical_ai.api.api.agents import router
from medical_ai.api.dependencies.auth import Principal, auth_guard
from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.application.skin_analysis import TrustworthySkinAnalysis
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.infrastructure.skin_artifacts import SkinArtifactStore


class MemoryStore:
    def __init__(self):
        self.items = {}

    def put_bytes(self, data, key, *, content_type=None):
        uri = self.uri_for_key(key)
        self.items[uri] = data
        return uri

    def uri_for_key(self, key):
        return "s3://skin-fixture/" + key

    def get_bytes(self, uri):
        return self.items[uri]

    def exists(self, uri):
        return uri in self.items

    def delete(self, uri):
        self.items.pop(uri, None)


class GovernedEvidence:
    allowed_roles = frozenset({"admin"})
    required_scopes = frozenset({"rag:read"})
    risk_level = "low"

    def __init__(self, name, calls):
        self.name, self.calls = name, calls

    def execute(self, request):
        self.calls.append((self.name, request.message))
        return ToolResult(tool_name=self.name, status="unavailable", error_code="insufficient_evidence")


def setup(candidate, *, runtime="torch"):
    _, model, _, _ = candidate
    # Do not manufacture calibrated confidence when no calibration artifact exists.
    predictor = LocalSkinPredictor(
        checkpoint_path=str(model / "model.pt"),
        metadata_path=str(model / "metadata.json"),
        calibration_path=str(model / "calibration.json"),
        runtime=runtime,
        onnx_path=str(model / "model.onnx"),
    )
    store = MemoryStore()
    service = TrustworthySkinAnalysis(
        resolver=PredictImage(predictor=predictor, object_store=store),
        predictor=predictor,
        artifacts=SkinArtifactStore(store),
    )
    tool = SkinDiseaseAnalysisTool(None, skin_analysis_service=service)
    calls = []
    registry = ToolRegistry([tool, GovernedEvidence("rag", calls), GovernedEvidence("knowledge_graph_lookup", calls)])
    app = FastAPI()
    app.state.container = SimpleNamespace(
        object_store=store, agent_runner=RunAgent(registry=registry, policy=ClinicalPolicy(), audit_sink=lambda _: None)
    )
    app.include_router(router)
    app.dependency_overrides[auth_guard] = lambda: Principal(
        "admin", "default", frozenset({"admin"}), frozenset({"ml:infer", "rag:read", "kg:read"})
    )
    return app, store, registry, calls


def picture(seed=1):
    buffer = BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (224, 224, 3), dtype=np.uint8)).save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


def test_multi_image_upload_runs_existing_langgraph_and_governed_evidence(candidate):
    app, store, _, calls = setup(candidate)
    with TestClient(app) as client:
        response = client.post(
            "/v1/agents/skin-analysis",
            files=[("files", ("a.png", picture(1), "image/png")), ("files", ("b.png", picture(2), "image/png"))],
            data={"top_k": "2"},
        )
    assert response.status_code == 200, response.text
    value = response.json()
    assert value["skin_analysis"] is not None, value
    assert value["escalated"] and value["skin_analysis"]["requires_review"]
    result = value["skin_analysis"]
    assert len(result["images"]) == 2 and result["release"] == "BLOCKED"
    assert all(len(image["top_predictions"]) == 2 for image in result["images"])
    assert {name for name, _ in calls} == {"rag", "knowledge_graph_lookup"}
    assert not any("/agent-skin/" in uri for uri in store.items)  # Original uploads are ephemeral.
    assert "s3://" not in json.dumps(result)


def test_invalid_upload_does_not_write_storage_or_invoke_models(candidate):
    app, store, _, calls = setup(candidate)
    with TestClient(app) as client:
        response = client.post("/v1/agents/skin-analysis", files=[("files", ("bad.png", b"not an image", "image/png"))])
    assert response.status_code == 400 and not store.items and not calls


def test_skin_upload_with_real_local_vector_retrieval_and_citation_governance(candidate):
    from medical_ai.agents.tools.evidence_validation_tool import EvidenceValidationTool
    from medical_ai.agents.tools.rag_tool import RagTool
    from tests.agents.test_ai01_rag_agent_e2e import _ingest_safe_evidence, _service

    app, store, registry, _ = setup(candidate)
    service = _service()
    document = _ingest_safe_evidence(service).document
    app.state.container.agent_runner = RunAgent(
        registry=ToolRegistry(
            [registry._tools["ml_inference"], RagTool(service), EvidenceValidationTool(service._repository)]
        ),
        policy=ClinicalPolicy(),
        audit_sink=lambda _: None,
    )
    app.dependency_overrides[auth_guard] = lambda: Principal(
        "clinician-1", "clinic-a", frozenset({"clinician"}), frozenset({"ml:infer", "rag:read"})
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/agents/skin-analysis",
            files={"files": ("image.png", picture(), "image/png")},
            data={"message": "What does the fictional dermatology evidence say?"},
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["skin_analysis"]["requires_review"] and result["escalated"]
    assert result["citations"][0]["document_id"] == document.document_id
    assert result["specialists_used"] == ["ml_inference", "rag", "evidence_validation"]
    assert not any("/agent-skin/" in uri for uri in store.items)


def test_unauthenticated_and_non_clinical_uploads_are_denied(candidate):
    app, _, _, _ = setup(candidate)
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        assert (
            client.post("/v1/agents/skin-analysis", files={"files": ("a.png", picture(), "image/png")}).status_code
            == 401
        )
    app.dependency_overrides[auth_guard] = lambda: Principal(
        "patient", "default", frozenset({"customer"}), frozenset({"ml:infer", "rag:read"})
    )
    with TestClient(app) as client:
        assert (
            client.post("/v1/agents/skin-analysis", files={"files": ("a.png", picture(), "image/png")}).status_code
            == 403
        )


def test_provider_tool_call_cannot_invent_image_paths_or_change_authority(candidate):
    _, _, registry, _ = setup(candidate)
    provider = ValidatedToolCalling(registry)
    request = AgentRequest(message="research image", roles={"admin"}, scopes={"ml:infer"}, image_uri="s3://bound/image")
    assert any(s["function"]["name"] == "ml_inference" for s in provider.schemas(request))
    result = provider.execute(
        {"call_id": "bad", "name": "ml_inference", "arguments": {"image_uri": "/private/other.png"}}, request
    )
    assert result.status == "rejected" and result.error_code == "invalid_request"


def test_skin_statuses_never_replace_missing_calibration_with_raw_confidence():
    class Analysis:
        status = "ABSTAINED"
        gradcam_artifact_id = None
        explanation_status = "EXPLANATION_UNAVAILABLE"
        artifact_revision = 1

        def __init__(self, score, calibrated):
            self.score, self.calibrated = score, calibrated

        def to_dict(self):
            return {
                "prediction": {
                    "probabilities": {"ECZEMA": self.score, "URTICARIA": 1 - self.score},
                    "calibration_status": "CALIBRATED" if self.calibrated else "CALIBRATION_UNAVAILABLE",
                    "calibrated_confidence": self.score if self.calibrated else None,
                }
            }

    for score, calibrated, expected in [
        (0.9, False, "UNKNOWN"),
        (0.55, True, "LOW_CONFIDENCE"),
        (0.9, True, "REQUIRES_REVIEW"),
    ]:
        tool = SkinDiseaseAnalysisTool(
            None,
            skin_analysis_service=SimpleNamespace(
                analyze=lambda score=score, calibrated=calibrated, **_: Analysis(score, calibrated)
            ),
        )
        value = tool.execute(AgentRequest(message="research", image_uri="s3://fixture/a")).data
        assert value["images"][0]["status"] == expected
        assert value["requires_review"] and value["release"] == "BLOCKED"
