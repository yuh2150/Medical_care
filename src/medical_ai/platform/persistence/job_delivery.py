"""Transactional job dispatch and fenced worker leases.

The outbox is written with the job. A periodic dispatcher is required for recovery.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine, select, update
from sqlalchemy.orm import Session

from medical_ai.platform.persistence.sqlalchemy_jobs import InferenceJobOutboxRow as Outbox
from medical_ai.platform.persistence.sqlalchemy_jobs import InferenceJobRow as Job

MAX_JOB_ATTEMPTS = 3
MAX_PUBLISH_ATTEMPTS = 8
RUN_LEASE = timedelta(minutes=12)
DISPATCH_LEASE = timedelta(minutes=1)
START_GRACE = timedelta(minutes=2)


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _backoff(attempt: int) -> timedelta:
    return timedelta(seconds=min(5 * 2 ** (attempt - 1), 300))


class JobDelivery:
    def __init__(self, engine: Engine, publish: Callable[[str, str], None]):
        self.engine = engine
        self.publish = publish

    def dispatch(self, job_id: str | None = None, limit: int = 50) -> int:
        """Claim then publish; a lost acknowledgement is safe because workers fence duplicates."""
        now = _now()
        with Session(self.engine) as session, session.begin():
            query = select(Outbox.job_id).where(
                Outbox.state.in_(("pending", "leased")),
                Outbox.next_attempt_at <= now,
                (Outbox.lease_until.is_(None)) | (Outbox.lease_until < now),
            ).order_by(Outbox.next_attempt_at).limit(limit)
            if job_id:
                query = query.where(Outbox.job_id == job_id)
            due = list(session.scalars(query.with_for_update(skip_locked=True)))
            tokens: dict[str, str] = {}
            for due_id in due:
                token = uuid.uuid4().hex
                session.execute(update(Outbox).where(Outbox.job_id == due_id).values(
                    state="leased", lease_until=now + DISPATCH_LEASE, dispatch_token=token,
                ))
                tokens[due_id] = token

        published = 0
        for due_id, token in tokens.items():
            with Session(self.engine) as session, session.begin():
                job = session.get(Job, due_id)
                if job is None or job.status != "queued":
                    outbox = session.get(Outbox, due_id)
                    if outbox and outbox.dispatch_token == token:
                        outbox.state = ("dispatched" if job and job.status == "running" else
                                        "failed" if job and job.status == "failed" else "done")
                        outbox.lease_until = None
                        outbox.dispatch_token = None
                    continue
                input_uri = job.input_uri
            error = None
            try:
                self.publish(due_id, input_uri)
                published += 1
            except Exception as exc:  # noqa: BLE001 - any publisher failure is retried from outbox
                error = exc
            with Session(self.engine) as session, session.begin():
                row = session.get(Outbox, due_id)
                if row is None or row.dispatch_token != token or row.state != "leased":
                    continue
                row.publish_attempts += 1
                row.lease_until = None
                row.dispatch_token = None
                if error is None:
                    row.state = "dispatched"
                    row.dispatched_at = _now()
                elif row.publish_attempts >= MAX_PUBLISH_ATTEMPTS:
                    row.state = "failed"
                    job = session.get(Job, due_id)
                    if job and job.status == "queued":
                        job.status = "failed"
                        job.error_message = "Job dispatch unavailable"
                        job.updated_at = _now()
                else:
                    row.state = "pending"
                    row.next_attempt_at = _now() + _backoff(row.publish_attempts)
        return published

    def claim(self, job_id: str, input_uri: str) -> str | None:
        """Only one delivery may move a queued job to running."""
        now = _now()
        token = uuid.uuid4().hex
        with Session(self.engine) as session, session.begin():
            changed = session.execute(update(Job).where(
                Job.job_id == job_id, Job.input_uri == input_uri,
                Job.status == "queued", Job.attempt_count < MAX_JOB_ATTEMPTS,
            ).values(status="running", attempt_count=Job.attempt_count + 1,
                     run_token=token, lease_expires_at=now + RUN_LEASE, updated_at=now))
            if changed.rowcount != 1:
                return None
            row = session.get(Outbox, job_id)
            if row:
                row.state = "dispatched"
        return token

    def finish(self, job_id: str, token: str, *, predictions: dict | None = None,
               report_uri: str | None = None, error_message: str | None = None) -> bool:
        """A late or redelivered worker cannot overwrite another attempt's result."""
        import json

        now = _now()
        with Session(self.engine) as session, session.begin():
            job = session.scalar(select(Job).where(
                Job.job_id == job_id, Job.status == "running", Job.run_token == token,
            ).with_for_update())
            if job is None:
                return False
            job.run_token = None
            job.lease_expires_at = None
            job.updated_at = now
            outbox = session.get(Outbox, job_id)
            if error_message is None:
                job.status = "completed"
                job.predictions = json.dumps(predictions) if predictions is not None else None
                job.report_uri = report_uri
                if outbox:
                    outbox.state = "done"
            elif job.attempt_count >= MAX_JOB_ATTEMPTS:
                job.status = "failed"
                job.error_message = error_message
                if outbox:
                    outbox.state = "failed"
            else:
                job.status = "queued"
                job.error_message = None
                if outbox:
                    outbox.state = "pending"
                    outbox.next_attempt_at = now + _backoff(job.attempt_count)
                    outbox.lease_until = None
        return True

    def recover(self, limit: int = 50) -> int:
        """Requeue expired runs and published messages never claimed by a worker."""
        now = _now()
        recovered = 0
        with Session(self.engine) as session, session.begin():
            stale = session.scalars(select(Job).where(
                Job.status == "running", Job.lease_expires_at < now,
            ).limit(limit).with_for_update(skip_locked=True)).all()
            for job in stale:
                outbox = session.get(Outbox, job.job_id)
                job.run_token = None
                job.lease_expires_at = None
                job.updated_at = now
                if job.attempt_count >= MAX_JOB_ATTEMPTS:
                    job.status = "failed"
                    job.error_message = "Inference timed out"
                    if outbox:
                        outbox.state = "failed"
                else:
                    job.status = "queued"
                    if outbox:
                        outbox.state = "pending"
                        outbox.next_attempt_at = now + _backoff(job.attempt_count)
                recovered += 1
            lost = session.scalars(select(Outbox).join(Job, Job.job_id == Outbox.job_id).where(
                Outbox.state == "dispatched", Outbox.dispatched_at < now - START_GRACE,
                Job.status == "queued",
            ).limit(limit).with_for_update(skip_locked=True)).all()
            for row in lost:
                if row.publish_attempts >= MAX_PUBLISH_ATTEMPTS:
                    row.state = "failed"
                    job = session.get(Job, row.job_id)
                    job.status = "failed"
                    job.error_message = "Job delivery unavailable"
                    job.updated_at = now
                else:
                    row.state = "pending"
                    row.next_attempt_at = now
                recovered += 1
        return recovered
