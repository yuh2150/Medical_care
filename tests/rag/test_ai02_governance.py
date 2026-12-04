from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, update
from sqlalchemy.pool import StaticPool

from medical_ai.api.api.rag import router as rag_router
from medical_ai.api.dependencies.auth import Principal, auth_guard
from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.domain.models import IngestConflict
from medical_ai.rag.infrastructure.repositories.postgres import (
    PostgresDocumentRepository,
    RagDocumentRow,
)
from tests.rag.test_canonical_runtime import build_service


def _approved_service():
    service = build_service(
        outbound_llm_policy=OutboundLlmPolicy(
            "approved",
            provider="approved-local",
            allowed_providers=frozenset({"approved-local"}),
            allowed_tenants=frozenset({"clinic-a"}),
        ),
        knowledge_classification="approved",
    )
    service._repository = PostgresDocumentRepository(
        "sqlite://",
        engine=create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        ),
    )
    service._repository.create_schema()
    return service


def _ingest(service):
    return service.ingest(
        tenant_id="clinic-a",
        source_name="reviewed-guide.txt",
        content=b"Fictional dermatology evidence requires qualified specialist review before conclusions.",
    ).document


def _transition(service, document_id: str, action: str, revision: int):
    return service.transition_governance(
        tenant_id="clinic-a",
        document_id=document_id,
        action=action,
        actor_id="reviewer-1",
        reason=f"{action}_policy_review",
        expected_revision=revision,
        classification="approved" if action == "submit" else None,
    )


def test_document_approval_and_revoke_are_version_scoped_and_audited():
    service = _approved_service()
    document = _ingest(service)
    before = service.answer(tenant_id="clinic-a", question="What does dermatology evidence say?")
    assert before.insufficient_evidence

    pending = _transition(service, document.document_id, "submit", 1)
    approved = _transition(service, document.document_id, "approve", 2)
    answer = service.answer(tenant_id="clinic-a", question="What does dermatology evidence say?")
    revoked = _transition(service, document.document_id, "revoke", 3)
    after = service.answer(tenant_id="clinic-a", question="What does dermatology evidence say?")

    assert pending.governance.approval_status == "pending_review"
    assert approved.governance.approval_status == "approved"
    assert answer.citations and not answer.insufficient_evidence
    assert revoked.governance.approval_status == "revoked"
    assert after.insufficient_evidence and not after.citations
    audit = service._repository.list_governance_audit(
        tenant_id="clinic-a", document_id=document.document_id
    )
    assert [item["action"] for item in audit] == ["submit", "approve", "revoke"]
    assert [item["revision"] for item in audit] == [2, 3, 4]
    assert all("Fictional dermatology" not in str(item) for item in audit)


def test_concurrent_approval_revision_race_and_cross_tenant_fail_closed():
    service = _approved_service()
    document = _ingest(service)
    _transition(service, document.document_id, "submit", 1)
    _transition(service, document.document_id, "approve", 2)

    with pytest.raises(IngestConflict):
        _transition(service, document.document_id, "approve", 2)
    assert service._repository.transition_governance(
        tenant_id="clinic-b",
        document_id=document.document_id,
        action="revoke",
        actor_id="reviewer-2",
        reason="cross_tenant_attempt",
        expected_revision=3,
    ) is None


def test_legacy_document_without_governance_classification_is_not_retrievable():
    service = _approved_service()
    document = _ingest(service)
    with service._repository._sessions.begin() as session:
        session.execute(
            update(RagDocumentRow)
            .where(RagDocumentRow.document_id == document.document_id)
            .values(governance_json="{}")
        )
    result = service.answer(tenant_id="clinic-a", question="What does dermatology evidence say?")
    assert result.insufficient_evidence and not result.contexts


def test_revoke_during_generation_invalidates_the_answer(monkeypatch):
    service = _approved_service()
    document = _ingest(service)
    _transition(service, document.document_id, "submit", 1)
    _transition(service, document.document_id, "approve", 2)
    original = service._llm.complete

    def revoke_then_answer(*, prompt: str) -> str:
        _transition(service, document.document_id, "revoke", 3)
        return original(prompt=prompt)

    monkeypatch.setattr(service._llm, "complete", revoke_then_answer)
    result = service.answer(tenant_id="clinic-a", question="What does dermatology evidence say?")
    assert result.insufficient_evidence and not result.citations


def test_provider_privacy_hard_denies_sensitive_request(monkeypatch):
    service = _approved_service()
    document = _ingest(service)
    _transition(service, document.document_id, "submit", 1)
    _transition(service, document.document_id, "approve", 2)
    monkeypatch.setattr(service._llm, "complete", lambda **_: pytest.fail("PHI reached provider"))
    result = service.answer(
        tenant_id="clinic-a", question="Summarize dermatology for patient@example.com"
    )
    assert result.insufficient_evidence
    assert result.provenance["outbound_provider_policy"] == "sensitive_request"


def test_governance_api_rejects_unauthorized_reviewer_and_cross_tenant():
    service = _approved_service()
    document = _ingest(service)
    app = FastAPI()
    app.state.container = SimpleNamespace(rag_service=service)
    app.include_router(rag_router)
    app.dependency_overrides[auth_guard] = lambda: Principal(
        "clinician-1", "clinic-a", frozenset({"clinician"}), frozenset({"rag:submit"})
    )
    client = TestClient(app)
    payload = {"tenant_id": "clinic-a", "expected_revision": 1, "reason": "reviewed_policy"}
    unauthorized = client.post(
        f"/v1/rag/documents/{document.document_id}/review/approve", json=payload
    )
    cross_tenant = client.post(
        f"/v1/rag/documents/{document.document_id}/review/submit",
        json={**payload, "tenant_id": "clinic-b", "classification": "approved"},
    )
    assert unauthorized.status_code == cross_tenant.status_code == 403
