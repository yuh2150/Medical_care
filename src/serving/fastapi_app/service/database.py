import os
from datetime import datetime
from typing import Generator

from sqlalchemy import DateTime, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from utils.env_vars import env_first


class Base(DeclarativeBase):
    pass


class InferenceJob(Base):
    __tablename__ = "inference_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    input_uri: Mapped[str] = mapped_column(Text())
    predictions: Mapped[str] = mapped_column(Text(), nullable=True)
    report_uri: Mapped[str] = mapped_column(Text(), nullable=True)
    error_message: Mapped[str] = mapped_column(Text(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(), default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(), default=datetime.utcnow)


def _db_url() -> str:
    # Keep precedence aligned with app/runtime and RAG DB settings.
    explicit_url = env_first("FASTAPI_DATABASE_URL", "APP_DATABASE_URL", "DATABASE_URL", "POSTGRES_URL")
    if explicit_url:
        return explicit_url

    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "postgres")
    db_name = os.getenv("POSTGRES_DB", "medicalcare")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"


def get_engine():
    return create_engine(_db_url(), pool_pre_ping=True)


def init_db():
    engine = get_engine()
    Base.metadata.create_all(engine)


def get_session() -> Generator[Session, None, None]:
    engine = get_engine()
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
