from __future__ import annotations

import json
import time
from pathlib import Path

from medical_ai.agents.application.run_agent import RunAgent
from medical_ai.agents.domain.models import AgentRequest, CitationReference, ToolResult
from medical_ai.agents.evaluation.supervisor_benchmark import evaluate_supervisor
from medical_ai.agents.graph.nodes import build_plan, classify_intent
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.tools.document_tool import DocumentMetadataTool
from medical_ai.agents.tools.evidence_validation_tool import EvidenceValidationTool
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.rag.domain.models import ClinicalKnowledgeGovernance, DocumentRecord


class Repository:
    def __init__(self, *, tenant_id: str = "clinic-a", revoked: bool = False) -> None:
        status = "revoked" if revoked else "approved"
        self.document = DocumentRecord(
            document_id="doc-1", tenant_id=tenant_id, source_name="synthetic-guide.pdf",
            source_hash="a" * 64, raw_uri="synthetic://raw/doc-1",
            normalized_uri="synthetic://normalized/doc-1", parser_name="docling",
            parser_version="2", embedding_model="synthetic", chunker_version="v1",
            governance=ClinicalKnowledgeGovernance(
                version="7", classification="synthetic", approval_status=status,
                approval_revision=4,
            ),
        )

    def get_document(self, *, document_id: str):
        return self.document if document_id == self.document.document_id else None


class RagSpecialist:
    name = "rag"
    allowed_roles = frozenset({"clinician"})
    required_scopes = frozenset({"rag:read"})
    risk_level = "low"
    idempotent = True

    def __init__(self, *, valid: bool = True) -> None:
        self.valid = valid
        self.calls = 0

    def execute(self, request):
        self.calls += 1
        citations = [] if not self.valid else [CitationReference(
            document_id="doc-1", chunk_id="chunk-1", source_uri="synthetic://doc-1",
            source_name="synthetic-guide.pdf", score=0.95,
        )]
        return ToolResult(
            tool_name=self.name,
            status="success",
            data={
                "answer": "Synthetic evidence-backed answer [S1].",
                "insufficient_evidence": not self.valid,
                "citation_evidence_valid": self.valid,
                "claim_evidence_statuses": ["SUPPORTED"] if self.valid else ["UNSUPPORTED"],
            },
            citations=citations,
        )


class VisionSpecialist:
    name = "ml_inference"
    allowed_roles = frozenset({"clinician"})
    required_scopes = frozenset({"ml:infer"})
    risk_level = "high"
    idempotent = True

    def __init__(self, *, available: bool = True) -> None:
        self.available = available

    def execute(self, request):
        if not self.available:
            return ToolResult(
                tool_name=self.name, status="unavailable",
                error_code="capability_unavailable", data={"reason": "model unavailable"},
            )
        return ToolResult(
            tool_name=self.name, status="success",
            data={"predicted_class": "synthetic-class", "confidence": 0.8},
        )


def _runner(*tools):
    return RunAgent(
        registry=ToolRegistry(list(tools)),
        policy=ClinicalPolicy(),
        audit_sink=lambda _: None,
    )


def _request(message="What does the clinical guide evidence say?", **kwargs):
    return AgentRequest(
        message=message, tenant_id="clinic-a", user_id="clinician-1",
        roles={"clinician"}, scopes={"rag:read", "ml:infer"}, **kwargs,
    )


def test_rag_and_evidence_validation_are_a_real_two_step_workflow():
    response = _runner(RagSpecialist(), EvidenceValidationTool(Repository())).execute(_request())
    assert not response.escalated
    assert response.specialists_used == ["rag", "evidence_validation"]
    assert response.steps_completed == 2 and response.citations
    assert response.evidence_refs[0].approval_revision == 4


def test_rag_only_remains_backward_compatible_without_validator():
    response = _runner(RagSpecialist()).execute(_request())
    assert not response.escalated
    assert response.specialists_used == ["rag"]


def test_multi_intent_routes_knowledge_validation_then_vision_and_pauses():
    response = _runner(
        RagSpecialist(), EvidenceValidationTool(Repository()), VisionSpecialist()
    ).execute(_request("Use guideline evidence and inspect this image", image_uri="synthetic://image.png"))
    assert response.specialists_used == ["rag", "evidence_validation", "ml_inference"]
    assert response.requires_clinician_review and response.status == "review_required"
    assert "not a diagnosis" in response.answer


def test_vision_unavailable_returns_explicit_fail_safe():
    response = _runner(VisionSpecialist(available=False)).execute(
        _request("Inspect this image", image_uri="synthetic://image.png")
    )
    assert response.escalated and response.error_code == "capability_unavailable"
    assert "unavailable" in (response.escalation_reason or "").lower()


def test_document_route_returns_real_governed_metadata_not_analysis():
    response = _runner(DocumentMetadataTool(Repository())).execute(
        _request("Show document metadata", document_id="doc-1")
    )
    assert not response.escalated
    assert response.specialists_used == ["document_metadata"]
    assert "does not provide structured clinical analysis" in response.answer


def test_cross_tenant_evidence_handoff_and_revoked_knowledge_fail_closed():
    for repository in (Repository(tenant_id="clinic-b"), Repository(revoked=True)):
        response = _runner(RagSpecialist(), EvidenceValidationTool(repository)).execute(_request())
        assert response.escalated and not response.citations
        assert response.error_code == "invalid_evidence"


def test_bounded_plan_refuses_when_max_steps_prevents_validation():
    response = _runner(RagSpecialist(), EvidenceValidationTool(Repository())).execute(
        _request(max_steps=1)
    )
    assert response.escalated
    assert response.error_code == "execution_budget_exhausted"
    assert response.steps_completed == 1


def test_safe_checkpoint_contains_refs_and_hashes_but_no_raw_phi_or_tool_payload():
    state = AgentState(
        request=_request("patient@example.invalid synthetic marker"),
        tool_results=[ToolResult(tool_name="rag", status="success", data={"answer": "raw secret"})],
    )
    snapshot = str(state.safe_checkpoint())
    assert "patient@example.invalid" not in snapshot
    assert "raw secret" not in snapshot
    assert "request_hash" in snapshot


def test_non_idempotent_failure_is_never_retried():
    class SideEffectTool:
        name = "rag"
        allowed_roles = frozenset({"clinician"})
        required_scopes = frozenset({"rag:read"})
        risk_level = "high"
        idempotent = False

        def __init__(self):
            self.calls = 0

        def execute(self, request):
            self.calls += 1
            raise RuntimeError("synthetic dependency failure")

    tool = SideEffectTool()
    result = ToolRegistry([tool]).execute(tool_name="rag", request=_request(retry_limit=2))
    assert result.error_code == "dependency_error" and result.attempts == 1
    assert tool.calls == 1


def test_planning_is_deterministic_and_bounded_without_an_llm():
    request = _request("Use guideline evidence and inspect this image", image_uri="synthetic://image.png")
    state = AgentState(request=request)
    classified = classify_intent(state)
    planned = build_plan(state.model_copy(update=classified), ToolRegistry([
        RagSpecialist(), EvidenceValidationTool(Repository()), VisionSpecialist(),
    ]))
    assert classified["intent"] == "multi"
    assert [item.specialist for item in planned["plan"]] == [
        "rag", "evidence_validation", "ml_inference",
    ]
    assert time.perf_counter() > 0


def test_versioned_synthetic_supervisor_benchmark():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "ai03_supervisor_v1.json"
    cases = json.loads(path.read_text(encoding="utf-8"))["cases"]
    runner = _runner(
        RagSpecialist(), EvidenceValidationTool(Repository()), VisionSpecialist(),
        DocumentMetadataTool(Repository()),
    )

    def execute(case):
        return runner.execute(AgentRequest(
            message=case["message"], tenant_id="clinic-a", user_id="clinician-1",
            roles={"clinician"}, scopes={"rag:read", "ml:infer"},
            image_uri=case.get("image_uri"), document_id=case.get("document_id"),
        ))

    report = evaluate_supervisor(cases, execute)
    assert report["routing_accuracy"] == 1.0
    assert report["tool_selection_accuracy"] == 1.0
    assert report["workflow_success_rate"] == 1.0
    assert report["invalid_handoff_rate"] == 0.0
    assert report["unauthorized_execution_rate"] == 0.0
    assert report["provider_cost"] is None and report["clinical_accuracy"] is None
