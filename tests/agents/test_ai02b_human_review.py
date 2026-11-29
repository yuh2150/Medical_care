from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from medical_ai.agents.hitl.models import (
    EvidenceRevision,
    ReviewAuthorizationDenied,
    ReviewConflict,
    ReviewNotFound,
    ReviewPolicyDenied,
    ReviewStatus,
)
from medical_ai.agents.hitl.service import HumanReviewService
from medical_ai.api.api.agents import router
from medical_ai.api.dependencies.auth import Principal, auth_guard
from medical_ai.platform.persistence.human_reviews import HumanReviewRepository


class DurableFakeCheckpointer:
    """Unit seam only; PostgreSQL durability is covered by the integration test."""

    def __init__(self, store: dict[str, dict], *, fail_resume_once: bool = False) -> None:
        self.store = store
        self.fail_resume_once = fail_resume_once

    def setup(self) -> None:
        return None

    def pause(self, *, thread_id: str, state: dict) -> None:
        self.store[thread_id] = dict(state)

    def resume(self, *, thread_id: str) -> None:
        if self.fail_resume_once:
            self.fail_resume_once = False
            raise RuntimeError("synthetic crash")
        self.store[thread_id]["phase"] = "completed"

    def checkpoint_values(self, *, thread_id: str) -> dict:
        return dict(self.store[thread_id])


def _service(tmp_path, *, store=None, validator=None, ttl=timedelta(minutes=30), fail_resume_once=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{tmp_path / 'review.db'}", connect_args={"check_same_thread": False}
    )
    repository = HumanReviewRepository("sqlite://", engine=engine)
    repository.create_schema()
    checkpointer = DurableFakeCheckpointer(store if store is not None else {}, fail_resume_once=fail_resume_once)
    service = HumanReviewService(
        repository=repository,
        checkpointer=checkpointer,
        policy_validator=validator or (lambda _: (True, "authorized")),
        token_ttl=ttl,
    )
    return service, checkpointer, repository


def _pause(service, **overrides):
    values = {
        "tenant_id": "clinic-a",
        "subject_id": "requester-1",
        "request_id": "request-1",
        "request_fingerprint": "synthetic non-patient dermatology review",
    }
    values.update(overrides)
    return service.pause(**values)


def _approve(service, paused, **overrides):
    values = {
        "review_id": paused.review.review_id,
        "tenant_id": "clinic-a",
        "actor_id": "reviewer-1",
        "roles": {"clinician_reviewer"},
        "scopes": {"agents:review"},
        "resume_token": paused.resume_token,
        "expected_revision": 1,
        "reason_code": "clinician_verified",
    }
    values.update(overrides)
    return service.approve(**values)


def test_pause_resume_survives_service_restart_and_checkpoint_has_no_phi(tmp_path):
    store: dict[str, dict] = {}
    first, _, _ = _service(tmp_path, store=store)
    paused = _pause(first, request_fingerprint="patient@example.com raw secret")
    second, _, repository = _service(tmp_path, store=store)

    completed = _approve(second, paused)

    assert completed.status == ReviewStatus.COMPLETED
    checkpoint_dump = str(store[paused.review.thread_id])
    assert "patient@example.com" not in checkpoint_dump
    assert paused.resume_token not in checkpoint_dump
    assert [item["transition"] for item in repository.list_audit(
        review_id=paused.review.review_id, tenant_id="clinic-a"
    )] == [
        "running_to_pending_review",
        "pending_review_to_approved",
        "approved_to_resuming",
        "resuming_to_completed",
    ]


def test_concurrent_resume_and_token_replay_are_denied(tmp_path):
    service, _, _ = _service(tmp_path)
    paused = _pause(service)

    def approve_once():
        try:
            return _approve(service, paused).status
        except ReviewConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: approve_once(), range(2)))
    assert outcomes.count(ReviewStatus.COMPLETED) == 1
    assert outcomes.count("conflict") == 1
    with pytest.raises(ReviewConflict):
        _approve(service, paused)


def test_cross_tenant_unauthorized_expired_and_rejected_reviews(tmp_path):
    service, _, _ = _service(tmp_path, ttl=timedelta(microseconds=1))
    paused = _pause(service)
    with pytest.raises(ReviewNotFound):
        service.get(review_id=paused.review.review_id, tenant_id="clinic-b")
    with pytest.raises(ReviewAuthorizationDenied):
        _approve(service, paused, roles={"clinician"})
    assert service.get(review_id=paused.review.review_id, tenant_id="clinic-a").status == ReviewStatus.EXPIRED

    service, _, _ = _service(tmp_path / "reject")
    paused = _pause(service)
    rejected = service.reject(
        review_id=paused.review.review_id, tenant_id="clinic-a", actor_id="reviewer-1",
        roles={"clinician_reviewer"}, scopes={"agents:review"}, expected_revision=1,
        reason_code="evidence_not_sufficient",
    )
    assert rejected.status == ReviewStatus.REJECTED
    with pytest.raises(ReviewConflict):
        _approve(service, paused)


def test_hard_privacy_deny_never_creates_review(tmp_path):
    service, checkpointer, _ = _service(tmp_path)
    with pytest.raises(ReviewPolicyDenied):
        _pause(service, hard_policy_denied=True)
    assert checkpointer.store == {}


def test_knowledge_revision_is_revalidated_before_resume(tmp_path):
    service, checkpointer, _ = _service(
        tmp_path, validator=lambda _: (False, "knowledge_revision_or_approval_changed")
    )
    paused = _pause(service, evidence=(EvidenceRevision("doc-1", "1", 3),))
    result = _approve(service, paused)
    assert result.status == ReviewStatus.CANCELLED
    assert checkpointer.store[result.thread_id]["phase"] == "pending_review"


def test_crash_retry_is_explicit_and_idempotent(tmp_path):
    service, checkpointer, _ = _service(tmp_path, fail_resume_once=True)
    paused = _pause(service)
    with pytest.raises(RuntimeError, match="synthetic crash"):
        _approve(service, paused)
    assert service.get(review_id=paused.review.review_id, tenant_id="clinic-a").status == ReviewStatus.RESUMING

    recovered = service.retry_interrupted(
        review_id=paused.review.review_id, tenant_id="clinic-a", actor_id="reviewer-1",
        roles={"clinician_reviewer"}, scopes={"agents:review"},
    )
    assert recovered.status == ReviewStatus.COMPLETED
    assert checkpointer.checkpoint_values(thread_id=recovered.thread_id)["phase"] == "completed"
    with pytest.raises(ReviewConflict):
        service.retry_interrupted(
            review_id=recovered.review_id, tenant_id="clinic-a", actor_id="reviewer-1",
            roles={"clinician_reviewer"}, scopes={"agents:review"},
        )


def test_review_api_enforces_tenant_role_scope_and_replay(tmp_path):
    service, _, _ = _service(tmp_path)
    paused = _pause(service)
    app = FastAPI()
    app.state.container = SimpleNamespace(human_review_service=service)
    app.include_router(router)
    principal = Principal(
        "reviewer-1", "clinic-a", frozenset({"clinician_reviewer"}),
        frozenset({"agents:review"}), credential_type="jwt",
    )
    app.dependency_overrides[auth_guard] = lambda: principal
    client = TestClient(app)
    payload = {
        "tenant_id": "clinic-a", "expected_revision": 1,
        "resume_token": paused.resume_token, "reason_code": "clinician_verified",
    }
    response = client.post(f"/v1/agents/reviews/{paused.review.review_id}/approve", json=payload)
    replay = client.post(f"/v1/agents/reviews/{paused.review.review_id}/approve", json=payload)
    cross_tenant = client.get(
        f"/v1/agents/reviews/{paused.review.review_id}", params={"tenant_id": "clinic-b"}
    )
    assert response.status_code == 200 and response.json()["status"] == "completed"
    assert replay.status_code == 409
    assert cross_tenant.status_code == 403
