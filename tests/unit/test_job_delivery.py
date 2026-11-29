from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from medical_ai.domain.jobs import InferenceJob
from medical_ai.platform.persistence.job_delivery import JobDelivery, _now
from medical_ai.platform.persistence.sqlalchemy_jobs import (
    Base,
    InferenceJobOutboxRow,
    InferenceJobRow,
    SqlAlchemyJobRepository,
)


def _db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    return engine


def _job(engine, job_id="j1"):
    with Session(engine) as session, session.begin():
        session.add(InferenceJobRow(job_id=job_id, status="queued", input_uri="s3://bucket/image"))
        session.add(InferenceJobOutboxRow(job_id=job_id))


def test_job_and_outbox_rollback_together():
    engine = _db()
    now = datetime.now(UTC)
    try:
        with Session(engine) as session, session.begin():
            SqlAlchemyJobRepository(session).add(InferenceJob(
                "j1", "queued", "s3://bucket/image", now, now,
                tenant_id="clinic-a", owner_id="user-1",
            ))
            session.flush()
            raise ValueError("abort")
    except ValueError:
        pass
    with Session(engine) as session:
        assert session.get(InferenceJobRow, "j1") is None
        assert session.get(InferenceJobOutboxRow, "j1") is None


def test_idempotency_hash_is_unique_at_database_boundary():
    engine = _db()
    now = datetime.now(UTC)
    with Session(engine) as session, session.begin():
        SqlAlchemyJobRepository(session).add(InferenceJob(
            "j1", "queued", "s3://bucket/image", now, now,
            idempotency_hash="same-hash", request_hash="same-image",
        ))
    try:
        with Session(engine) as session, session.begin():
            SqlAlchemyJobRepository(session).add(InferenceJob(
                "j2", "queued", "s3://bucket/image", now, now,
                idempotency_hash="same-hash", request_hash="same-image",
            ))
    except IntegrityError:
        pass
    else:
        raise AssertionError("Duplicate idempotency hash was accepted")
    with Session(engine) as session:
        assert session.get(InferenceJobRow, "j2") is None
        assert session.get(InferenceJobOutboxRow, "j2") is None


def test_broker_outage_is_durable_and_retries_with_backoff():
    engine = _db()
    _job(engine)
    delivery = JobDelivery(engine, lambda *_: (_ for _ in ()).throw(ConnectionError("broker")))
    assert delivery.dispatch() == 0
    with Session(engine) as session:
        row = session.get(InferenceJobOutboxRow, "j1")
        assert row.state == "pending" and row.publish_attempts == 1
        assert row.next_attempt_at > _now()
        assert session.get(InferenceJobRow, "j1").status == "queued"
    assert delivery.dispatch() == 0  # backoff prevents immediate retry
    sent = []
    delivery.publish = lambda *args: sent.append(args)
    with Session(engine) as session, session.begin():
        session.get(InferenceJobOutboxRow, "j1").next_attempt_at = _now() - timedelta(seconds=1)
    assert delivery.dispatch() == 1
    assert sent == [("j1", "s3://bucket/image")]


def test_duplicate_delivery_and_late_completion_are_fenced():
    engine = _db()
    _job(engine)
    delivery = JobDelivery(engine, lambda *_: None)
    assert delivery.claim("j1", "wrong-uri") is None
    token = delivery.claim("j1", "s3://bucket/image")
    assert token
    assert delivery.claim("j1", "s3://bucket/image") is None
    assert not delivery.finish("j1", "old-token", predictions={"wrong": True})
    assert delivery.finish("j1", token, predictions={"ok": True})
    assert not delivery.finish("j1", token, predictions={"wrong": True})
    with Session(engine) as session:
        assert session.get(InferenceJobRow, "j1").predictions == '{"ok": true}'
        assert session.get(InferenceJobOutboxRow, "j1").state == "done"


def test_predictor_failures_have_finite_retries():
    engine = _db()
    _job(engine)
    delivery = JobDelivery(engine, lambda *_: None)
    for attempt in range(1, 4):
        token = delivery.claim("j1", "s3://bucket/image")
        assert token
        assert delivery.finish("j1", token, error_message="Inference failed")
        with Session(engine) as session:
            job = session.get(InferenceJobRow, "j1")
            assert job.attempt_count == attempt
            assert job.status == ("failed" if attempt == 3 else "queued")
    assert delivery.claim("j1", "s3://bucket/image") is None


def test_worker_crash_and_lost_broker_message_recover():
    engine = _db()
    _job(engine)
    delivery = JobDelivery(engine, lambda *_: None)
    first = delivery.claim("j1", "s3://bucket/image")
    with Session(engine) as session, session.begin():
        session.get(InferenceJobRow, "j1").lease_expires_at = _now() - timedelta(seconds=1)
    assert delivery.recover() == 1
    second = delivery.claim("j1", "s3://bucket/image")
    assert second and second != first
    assert not delivery.finish("j1", first, predictions={"stale": True})
    assert delivery.finish("j1", second, predictions={"fresh": True})
    _job(engine, "j2")
    with Session(engine) as session, session.begin():
        outbox = session.get(InferenceJobOutboxRow, "j2")
        outbox.state = "dispatched"
        outbox.dispatched_at = _now() - timedelta(minutes=3)
    assert delivery.recover() == 1
    with Session(engine) as session:
        assert session.get(InferenceJobOutboxRow, "j2").state == "pending"


def test_publish_attempts_end_in_visible_failure():
    engine = _db()
    _job(engine)
    with Session(engine) as session, session.begin():
        session.get(InferenceJobOutboxRow, "j1").publish_attempts = 7
    delivery = JobDelivery(engine, lambda *_: (_ for _ in ()).throw(ConnectionError("broker")))
    assert delivery.dispatch() == 0
    with Session(engine) as session:
        assert session.get(InferenceJobRow, "j1").status == "failed"
        assert session.get(InferenceJobOutboxRow, "j1").state == "failed"


def test_repeated_worker_crashes_end_in_visible_timeout_failure():
    engine = _db()
    _job(engine)
    delivery = JobDelivery(engine, lambda *_: None)
    for _ in range(3):
        assert delivery.claim("j1", "s3://bucket/image")
        with Session(engine) as session, session.begin():
            session.get(InferenceJobRow, "j1").lease_expires_at = _now() - timedelta(seconds=1)
        assert delivery.recover() == 1
    with Session(engine) as session:
        job = session.get(InferenceJobRow, "j1")
        assert (job.status, job.error_message, job.attempt_count) == ("failed", "Inference timed out", 3)
        assert session.get(InferenceJobOutboxRow, "j1").state == "failed"
