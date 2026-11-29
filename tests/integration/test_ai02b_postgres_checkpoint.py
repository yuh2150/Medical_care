from __future__ import annotations

import os

import pytest

from medical_ai.agents.hitl.service import HumanReviewService
from medical_ai.platform.persistence.human_reviews import HumanReviewRepository
from medical_ai.platform.persistence.langgraph_reviews import PostgresReviewCheckpointer


@pytest.mark.integration
def test_postgres_checkpoint_resume_survives_process_service_recreation():
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip("TEST_POSTGRES_URL is required for disposable PostgreSQL integration")
    repository = HumanReviewRepository(database_url)
    repository.create_schema()
    checkpointer = PostgresReviewCheckpointer(database_url)
    first = HumanReviewService(
        repository=repository, checkpointer=checkpointer,
        policy_validator=lambda _: (True, "authorized"),
    )
    first.setup()
    raw_marker = "synthetic-user@example.invalid must-not-be-checkpointed"
    paused = first.pause(
        tenant_id="synthetic-clinic", subject_id="synthetic-user", request_id="synthetic-request",
        request_fingerprint=raw_marker,
    )

    second_checkpointer = PostgresReviewCheckpointer(database_url)
    second = HumanReviewService(
        repository=HumanReviewRepository(database_url),
        checkpointer=second_checkpointer,
        policy_validator=lambda _: (True, "authorized"),
    )
    completed = second.approve(
        review_id=paused.review.review_id, tenant_id="synthetic-clinic", actor_id="synthetic-reviewer",
        roles={"clinician_reviewer"}, scopes={"agents:review"}, resume_token=paused.resume_token,
        expected_revision=1, reason_code="synthetic_review_complete",
    )
    assert completed.status.value == "completed"
    checkpoint_values = second_checkpointer.checkpoint_values(thread_id=completed.thread_id)
    assert raw_marker not in str(checkpoint_values)
    assert paused.resume_token not in str(checkpoint_values)
