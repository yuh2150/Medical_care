import json
from collections.abc import Generator
from datetime import UTC, datetime
from typing import Any, Self

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from medical_ai.application.ports import JobRepositoryPort, UnitOfWork
from medical_ai.core.settings import ApplicationSettings
from medical_ai.domain.jobs import InferenceJob, JobPersistenceConflict


class Base(DeclarativeBase):
    pass


class InferenceJobRow(Base):
    __tablename__ = "inference_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    tenant_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    owner_id: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    input_uri: Mapped[str] = mapped_column(Text())
    predictions: Mapped[str] = mapped_column(Text(), nullable=True)
    report_uri: Mapped[str] = mapped_column(Text(), nullable=True)
    error_message: Mapped[str] = mapped_column(Text(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(), default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(), default=datetime.utcnow)
    idempotency_hash: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    request_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0)
    run_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(), nullable=True)


class InferenceJobOutboxRow(Base):
    __tablename__ = "inference_job_outbox"

    job_id: Mapped[str] = mapped_column(String(64), ForeignKey("inference_jobs.job_id"), primary_key=True)
    state: Mapped[str] = mapped_column(String(16), default="pending")
    publish_attempts: Mapped[int] = mapped_column(Integer, default=0)
    next_attempt_at: Mapped[datetime] = mapped_column(DateTime(), default=datetime.utcnow)
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(), nullable=True)
    dispatch_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(), nullable=True)


def get_engine(settings: ApplicationSettings | None = None):
    settings = settings or ApplicationSettings.from_env()
    return create_engine(settings.database_url, pool_pre_ping=True)


def init_db(settings: ApplicationSettings | None = None):
    from medical_ai.platform.persistence.migrations import upgrade_database

    engine = get_engine(settings)
    try:
        upgrade_database(engine)
    finally:
        engine.dispose()


def get_session(settings: ApplicationSettings | None = None) -> Generator[Session, None, None]:
    engine = get_engine(settings)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _to_domain(row: InferenceJobRow) -> InferenceJob:
    return InferenceJob(
        job_id=row.job_id,
        tenant_id=row.tenant_id,
        owner_id=row.owner_id,
        status=row.status,
        input_uri=row.input_uri,
        predictions=json.loads(row.predictions) if row.predictions else None,
        report_uri=row.report_uri,
        error_message=row.error_message,
        created_at=row.created_at,
        updated_at=row.updated_at,
        idempotency_hash=row.idempotency_hash,
        request_hash=row.request_hash,
        attempt_count=row.attempt_count,
    )


class SqlAlchemyJobRepository(JobRepositoryPort):
    def __init__(self, session: Session):
        self._session = session

    def add(self, job: InferenceJob) -> InferenceJob:
        self._session.add(
            InferenceJobRow(
                job_id=job.job_id,
                tenant_id=job.tenant_id,
                owner_id=job.owner_id,
                status=job.status,
                input_uri=job.input_uri,
                predictions=json.dumps(job.predictions) if job.predictions else None,
                report_uri=job.report_uri,
                error_message=job.error_message,
                created_at=job.created_at,
                updated_at=job.updated_at,
                idempotency_hash=job.idempotency_hash,
                request_hash=job.request_hash,
            )
        )
        # PostgreSQL enforces the outbox FK during flush. There is no ORM
        # relationship between these rows, so make parent-before-child ordering explicit.
        self._session.flush()
        self._session.add(InferenceJobOutboxRow(job_id=job.job_id))
        return job

    def find_by_idempotency_hash(self, key_hash: str) -> InferenceJob | None:
        row = self._session.scalar(select(InferenceJobRow).where(InferenceJobRow.idempotency_hash == key_hash))
        return _to_domain(row) if row else None

    def get(self, job_id: str) -> InferenceJob | None:
        row = self._session.get(InferenceJobRow, job_id)
        return _to_domain(row) if row else None

    def update(
        self,
        job_id: str,
        *,
        status: str,
        predictions: dict[str, Any] | None = None,
        report_uri: str | None = None,
        error_message: str | None = None,
    ) -> InferenceJob | None:
        row = self._session.get(InferenceJobRow, job_id)
        if row is None:
            return None
        row.status = status
        if predictions is not None:
            row.predictions = json.dumps(predictions)
        if report_uri is not None:
            row.report_uri = report_uri
        if error_message is not None:
            row.error_message = error_message
        row.updated_at = datetime.now(UTC).replace(tzinfo=None)
        return _to_domain(row)


class SqlAlchemyUnitOfWork(UnitOfWork):
    def __init__(self, settings: ApplicationSettings):
        self._session_factory = sessionmaker(bind=get_engine(settings), autoflush=False, autocommit=False)
        self._session: Session | None = None
        self.jobs: JobRepositoryPort

    def __enter__(self) -> Self:
        self._session = self._session_factory()
        self.jobs = SqlAlchemyJobRepository(self._session)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._session is None:
            return
        if exc_type is not None:
            self._session.rollback()
        self._session.close()

    def commit(self) -> None:
        if self._session is None:
            raise RuntimeError("UnitOfWork must be entered before commit.")
        try:
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()
            raise JobPersistenceConflict from exc

    def rollback(self) -> None:
        if self._session is not None:
            self._session.rollback()
