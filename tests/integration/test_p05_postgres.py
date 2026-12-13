"""Isolated PostgreSQL checks; never fall back to application DATABASE_URL."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from medical_ai.domain.jobs import InferenceJob
from medical_ai.platform.persistence import migrations
from medical_ai.platform.persistence.job_delivery import JobDelivery
from medical_ai.platform.persistence.sqlalchemy_jobs import SqlAlchemyJobRepository
from medical_ai.rag.domain.models import ChunkRecord, ClinicalKnowledgeGovernance, DocumentRecord
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository

APPROVED_GOVERNANCE = ClinicalKnowledgeGovernance(
    classification="approved", approval_status="approved", approval_revision=1
)
READY_METADATA = {
    "pipeline_version": "pipeline-1",
    "parser_version": "1",
    "chunker_version": "chunker",
    "embedding_version": "embed",
    "knowledge_classification": "approved",
    "approval_status": "approved",
    "approval_revision": 1,
}


@pytest.fixture
def isolated_postgres():
    url = os.getenv("P05_POSTGRES_URL")
    target = os.getenv("P05_DATABASE_VERIFIED")
    if not url or target not in {"test", "staging"}:
        pytest.skip("Set P05_POSTGRES_URL and P05_DATABASE_VERIFIED=test|staging explicitly")
    if make_url(url).get_backend_name() != "postgresql":
        pytest.fail("P05_POSTGRES_URL must use PostgreSQL")
    schema = f"p05_{uuid4().hex}"
    admin_engine = create_engine(url, pool_pre_ping=True)
    with admin_engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    test_engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"}, pool_pre_ping=True)
    try:
        yield test_engine
    finally:
        test_engine.dispose()
        with admin_engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin_engine.dispose()


@pytest.mark.integration
def test_fresh_idempotent_and_concurrent_migrations(isolated_postgres):
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: migrations.upgrade_database(isolated_postgres), range(3)))
    assert results.count(["0001", "0002", "0003", "0004", "0005", "0006", "0007", "0008", "0009"]) == 1
    assert results.count([]) == 2
    assert migrations.upgrade_database(isolated_postgres) == []
    with isolated_postgres.connect() as connection:
        versions = connection.execute(text("SELECT version FROM schema_migrations ORDER BY version")).scalars().all()
    assert versions == ["0001", "0002", "0003", "0004", "0005", "0006", "0007", "0008", "0009"]
    assert {"kg_assertions", "kg_assertion_audit", "kg_projection_outbox", "kg_snapshots"}.issubset(
        inspect(isolated_postgres).get_table_names()
    )


@pytest.mark.integration
def test_existing_job_remains_unowned_and_new_job_persists_owner(isolated_postgres):
    baseline = (migrations.VERSIONS / "0001_initial_schema.sql").read_text(encoding="utf-8")
    with isolated_postgres.begin() as connection:
        for statement in baseline.split(";"):
            if statement.strip():
                connection.execute(text(statement.strip()))
        connection.execute(
            text(
                "INSERT INTO inference_jobs (job_id, status, input_uri, created_at, updated_at) "
                "VALUES ('legacy-job', 'completed', 's3://bucket/legacy', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(text("ALTER TABLE rag_documents ADD COLUMN governance_json TEXT NOT NULL DEFAULT '{}'"))
    migrations.upgrade_database(isolated_postgres)
    now = datetime.now(UTC)
    sessions = sessionmaker(bind=isolated_postgres)
    with sessions.begin() as session:
        jobs = SqlAlchemyJobRepository(session)
        jobs.add(
            InferenceJob("new-job", "queued", "s3://bucket/new", now, now, tenant_id="clinic-a", owner_id="clinician-1")
        )
    with sessions() as session:
        jobs = SqlAlchemyJobRepository(session)
        assert jobs.get("legacy-job").owner_id is None
        new_job = jobs.get("new-job")
        assert (new_job.tenant_id, new_job.owner_id) == ("clinic-a", "clinician-1")


@pytest.mark.integration
def test_failed_migration_rolls_back_every_version(isolated_postgres, tmp_path, monkeypatch):
    (tmp_path / "0001_probe.sql").write_text("CREATE TABLE p05_probe (id INTEGER);", encoding="utf-8")
    (tmp_path / "0002_broken.sql").write_text("THIS IS INVALID SQL;", encoding="utf-8")
    monkeypatch.setattr(migrations, "VERSIONS", tmp_path)
    with pytest.raises(SQLAlchemyError):
        migrations.upgrade_database(isolated_postgres)
    assert not inspect(isolated_postgres).has_table("p05_probe")
    assert not inspect(isolated_postgres).has_table("schema_migrations")


@pytest.mark.integration
def test_outbox_dispatch_and_worker_fencing_on_postgres(isolated_postgres):
    migrations.upgrade_database(isolated_postgres)
    now = datetime.now(UTC)
    with sessionmaker(bind=isolated_postgres).begin() as session:
        SqlAlchemyJobRepository(session).add(
            InferenceJob(
                "pg-job",
                "queued",
                "s3://bucket/image",
                now,
                now,
                tenant_id="clinic-a",
                owner_id="clinician-1",
            )
        )
    sent = []
    delivery = JobDelivery(isolated_postgres, lambda *args: sent.append(args))
    assert delivery.dispatch() == 1
    assert sent == [("pg-job", "s3://bucket/image")]
    token = delivery.claim("pg-job", "s3://bucket/image")
    assert token and delivery.claim("pg-job", "s3://bucket/image") is None
    assert delivery.finish("pg-job", token, predictions={"class": "mel"})
    assert not delivery.finish("pg-job", token, predictions={"class": "wrong"})
    with sessionmaker(bind=isolated_postgres)() as session:
        job = SqlAlchemyJobRepository(session).get("pg-job")
        assert (job.status, job.predictions, job.tenant_id, job.owner_id) == (
            "completed",
            {"class": "mel"},
            "clinic-a",
            "clinician-1",
        )


@pytest.mark.integration
def test_rag_state_and_source_version_cas_on_postgres(isolated_postgres):
    migrations.upgrade_database(isolated_postgres)
    repository = PostgresDocumentRepository("unused", engine=isolated_postgres)
    first, token_a = repository.claim_ingest(
        document_id="00000000-0000-0000-0000-000000000011",
        tenant_id="clinic-a",
        source_name="guide.txt",
        source_hash="a" * 64,
        pipeline_version="pipeline-1",
    )
    second, token_b = repository.claim_ingest(
        document_id="00000000-0000-0000-0000-000000000022",
        tenant_id="clinic-a",
        source_name="guide.txt",
        source_hash="b" * 64,
        pipeline_version="pipeline-1",
    )
    assert first == second == "claimed"
    document_b = DocumentRecord(
        "00000000-0000-0000-0000-000000000022",
        "clinic-a",
        "guide.txt",
        "b" * 64,
        "s3://bucket/raw-b",
        "s3://bucket/normalized-b",
        "test",
        "1",
        "embed",
        "chunker",
        APPROVED_GOVERNANCE,
    )
    chunk_b = ChunkRecord(
        "00000000-0000-0000-0000-000000000033", document_b.document_id, "clinic-a", "content", 0, 7, READY_METADATA
    )
    assert repository.complete_ingest(document=document_b, chunks=[chunk_b], token=token_b)
    document_a = DocumentRecord(
        "00000000-0000-0000-0000-000000000011",
        "clinic-a",
        "guide.txt",
        "a" * 64,
        "s3://bucket/raw-a",
        "s3://bucket/normalized-a",
        "test",
        "1",
        "embed",
        "chunker",
    )
    assert not repository.complete_ingest(document=document_a, chunks=[], token=token_a)
    assert repository.get_ingest(document_id=document_a.document_id).error_code == "VersionConflict"
    assert [
        chunk.chunk_id
        for chunk in repository.get_ready_chunks(
            tenant_id="clinic-a",
            chunk_ids=[chunk_b.chunk_id],
        )
    ] == [chunk_b.chunk_id]
    assert not repository.get_ready_chunks(tenant_id="clinic-b", chunk_ids=[chunk_b.chunk_id])


@pytest.mark.integration
def test_staged_promotion_and_retirement_transaction_on_postgres(isolated_postgres):
    migrations.upgrade_database(isolated_postgres)
    repository = PostgresDocumentRepository("unused", engine=isolated_postgres)
    old_id = "00000000-0000-0000-0000-000000000041"
    new_id = "00000000-0000-0000-0000-000000000042"
    _, old_token = repository.claim_ingest(
        document_id=old_id,
        tenant_id="clinic-a",
        source_name="guide.txt",
        source_hash="a" * 64,
        pipeline_version="pipeline-1",
    )
    old = DocumentRecord(
        old_id,
        "clinic-a",
        "guide.txt",
        "a" * 64,
        "s3://bucket/old",
        "s3://bucket/old.json",
        "test",
        "1",
        "embed",
        "chunker",
        APPROVED_GOVERNANCE,
    )
    old_chunk = ChunkRecord("00000000-0000-0000-0000-000000000043", old_id, "clinic-a", "old", 0, 3, READY_METADATA)
    assert repository.complete_ingest(document=old, chunks=[old_chunk], token=old_token)
    _, new_token = repository.claim_ingest(
        document_id=new_id,
        tenant_id="clinic-a",
        source_name="guide.txt",
        source_hash="b" * 64,
        pipeline_version="pipeline-1",
        promotion_mode="staged",
        parent_document_id=old_id,
    )
    new = DocumentRecord(
        new_id,
        "clinic-a",
        "guide.txt",
        "b" * 64,
        "s3://bucket/new",
        "s3://bucket/new.json",
        "test",
        "1",
        "embed",
        "chunker",
        APPROVED_GOVERNANCE,
    )
    new_chunk = ChunkRecord("00000000-0000-0000-0000-000000000044", new_id, "clinic-a", "new", 0, 3, READY_METADATA)
    assert repository.complete_ingest(document=new, chunks=[new_chunk], token=new_token)
    assert repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (old_id, 1)
    assert repository.promote(tenant_id="clinic-a", document_id=new_id, expected_revision=1, actor_id="admin-1")
    assert not repository.promote(tenant_id="clinic-a", document_id=new_id, expected_revision=1, actor_id="admin-1")
    assert repository.retire(tenant_id="clinic-a", document_id=old_id, actor_id="admin-1", reason_code="superseded")
    assert not repository.get_ready_chunks(tenant_id="clinic-a", chunk_ids=[old_chunk.chunk_id])
    assert repository.get_ready_chunks(tenant_id="clinic-a", chunk_ids=[new_chunk.chunk_id])
