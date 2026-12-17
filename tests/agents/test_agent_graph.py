from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from medical_ai.agents.application.run_agent import RunAgent, audit_payload
from medical_ai.agents.domain.models import AgentRequest, CitationReference, ToolResult
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.tools.fhir_tools import create_fhir_tool_if_ready
from medical_ai.agents.tools.ml_inference_tool import MlInferenceTool
from medical_ai.agents.tools.rag_tool import RagTool
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.ml.domain.models import ModelIdentity, PredictionResult
from medical_ai.rag.domain.models import Citation


class FakeRagTool:
    name = "rag"
    allowed_roles = frozenset({"clinical_user"})
    required_scopes = frozenset({"rag:read"})

    def __init__(self, *, sufficient: bool = True) -> None:
        self.called = False
        self.sufficient = sufficient

    def execute(self, request: AgentRequest) -> ToolResult:
        self.called = True
        citations = []
        if self.sufficient:
            citations = [
                CitationReference(
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    source_uri="s3://documents/doc-1",
                    source_name="guide.pdf",
                    score=0.9,
                )
            ]
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "answer": "Evidence-backed answer",
                "insufficient_evidence": not self.sufficient,
                "citation_evidence_valid": self.sufficient,
            },
            citations=citations,
        )


class FakeMlTool:
    name = "ml_inference"
    allowed_roles = frozenset({"clinician"})
    required_scopes = frozenset({"ml:infer"})

    def __init__(self) -> None:
        self.called = False

    def execute(self, request: AgentRequest) -> ToolResult:
        self.called = True
        return ToolResult(tool_name=self.name, status="success", data={"predicted_class": "mel", "confidence": 0.9})


def _runner(*tools):
    audit_events = []
    runner = RunAgent(registry=ToolRegistry(list(tools)), policy=ClinicalPolicy(), audit_sink=audit_events.append)
    return runner, audit_events


def test_typed_agent_state_rejects_missing_request():
    with pytest.raises(ValidationError):
        AgentState.model_validate({})


def test_rag_route_propagates_citations_and_audits_without_raw_pii():
    rag = FakeRagTool()
    runner, audit_events = _runner(rag)
    response = runner.execute(
        AgentRequest(
            message="What does the clinical guide say?",
            user_id="patient-123",
            roles={"clinical_user"},
            scopes={"rag:read"},
            request_id="trace-1",
        )
    )
    assert rag.called
    assert not response.escalated
    assert response.citations[0].chunk_id == "chunk-1"
    payload = audit_payload(audit_events[0])
    assert payload["request_id"] != "trace-1" and len(payload["request_id"]) == 32
    assert payload["tools_called"] == ["rag"]
    assert "patient-123" not in str(payload)


def test_ml_route_calls_ml_tool_then_requires_clinician_escalation():
    ml = FakeMlTool()
    runner, _ = _runner(ml)
    response = runner.execute(
        AgentRequest(
            message="Classify this image", image_uri="s3://uploads/image.png", roles={"clinician"}, scopes={"ml:infer"}
        )
    )
    assert ml.called
    assert response.escalated
    assert "not a diagnosis" in response.answer


def test_tool_registry_rejects_unauthorized_tool_before_execution():
    rag = FakeRagTool()
    runner, audit_events = _runner(rag)
    response = runner.execute(AgentRequest(message="Need evidence", roles={"visitor"}, scopes=set()))
    assert not rag.called
    assert response.escalated
    assert audit_events[0].outcome == "rejected"
    assert "Role is not allowed" in audit_events[0].authorization[0].reason


def test_no_evidence_forces_escalation():
    runner, _ = _runner(FakeRagTool(sufficient=False))
    response = runner.execute(AgentRequest(message="Need evidence", roles={"clinical_user"}, scopes={"rag:read"}))
    assert response.escalated
    assert response.escalation_reason == "Retrieved evidence is insufficient for a clinical response."


def test_rag_tool_calls_the_canonical_rag_service():
    citation = Citation(
        document_id="doc-1",
        chunk_id="chunk-1",
        source_uri="s3://documents/doc-1",
        source_name="guide.pdf",
        start_offset=0,
        end_offset=10,
        score=0.9,
    )
    service = SimpleNamespace(
        answer=lambda **_: SimpleNamespace(
            answer="Evidence",
            citations=[citation],
            insufficient_evidence=False,
            provenance={"citation_evidence_valid": True},
        )
    )
    result = RagTool(service).execute(AgentRequest(message="Question", roles={"clinical_user"}, scopes={"rag:read"}))
    assert result.status == "success"
    assert result.citations[0].document_id == "doc-1"


def test_skin_tool_cannot_bypass_trustworthy_analysis_with_generic_predictor():
    class PredictImageService:
        def __init__(self) -> None:
            self.request_id = None

        def execute(self, image, *, request_id):
            self.request_id = request_id
            assert image.value == "s3://uploads/image.png"
            return PredictionResult(
                predicted_class="ECZEMA",
                confidence=0.9,
                model=ModelIdentity(name="model", uri="models:/model@champion", version="1", alias="champion"),
            )

    service = PredictImageService()
    result = MlInferenceTool(service).execute(
        AgentRequest(message="Classify", image_uri="s3://uploads/image.png", request_id="trace-ml")
    )
    assert result.status == "unavailable"
    assert result.data["status"] == "MODEL_UNAVAILABLE"
    assert service.request_id is None


def test_agent_package_has_no_direct_infrastructure_dependencies():
    root = Path(__file__).resolve().parents[2] / "src" / "medical_ai" / "agents"
    forbidden = ("qdrant", "sqlalchemy", "boto3", "minio", "mlflow", "torch")
    imports = "\n".join(path.read_text(encoding="utf-8") for path in root.rglob("*.py"))
    assert not any(token in imports.lower() for token in forbidden)


def test_fhir_tool_is_not_registered_without_a_real_compliant_adapter():
    assert create_fhir_tool_if_ready(adapter=None, configuration_valid=True, compliance_ready=True) is None
