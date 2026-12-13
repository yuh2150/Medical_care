from __future__ import annotations

from sqlalchemy import create_engine, inspect, text

from medical_ai.platform.persistence.migrations import VERSIONS, upgrade_database


def test_versioned_migrations_create_schema_and_are_idempotent():
    engine = create_engine("sqlite://")
    assert upgrade_database(engine) == ["0001", "0002", "0003", "0004", "0005", "0006", "0007", "0008", "0009"]
    assert upgrade_database(engine) == []
    inspector = inspect(engine)
    assert {
        "inference_jobs",
        "inference_job_outbox",
        "rag_documents",
        "rag_chunks",
        "rag_sources",
        "rag_ingestions",
        "rag_retirements",
        "rag_managed_deletions",
        "rag_lifecycle_audit",
        "schema_migrations",
        "agent_human_reviews",
        "agent_human_review_audit",
        "kg_assertions",
        "kg_assertion_audit",
        "kg_projection_outbox",
        "kg_snapshots",
    }.issubset(inspector.get_table_names())
    assert {"tenant_id", "owner_id"}.issubset({column["name"] for column in inspector.get_columns("inference_jobs")})
    assert "governance_json" in {column["name"] for column in inspector.get_columns("rag_documents")}


def test_migrations_upgrade_existing_rows_without_assigning_false_owner():
    engine = create_engine("sqlite://")
    baseline = (VERSIONS / "0001_initial_schema.sql").read_text(encoding="utf-8")
    with engine.begin() as connection:
        for statement in baseline.split(";"):
            if statement.strip():
                connection.execute(text(statement.strip()))
        connection.execute(
            text(
                "INSERT INTO inference_jobs (job_id, status, input_uri, created_at, updated_at) "
                "VALUES ('old-job', 'completed', 's3://bucket/image', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(text("ALTER TABLE rag_documents ADD COLUMN governance_json TEXT NOT NULL DEFAULT '{}'"))
        connection.execute(
            text(
                "INSERT INTO rag_documents (document_id, tenant_id, source_name, source_hash, raw_uri, normalized_uri, "
                "parser_name, parser_version, embedding_model, chunker_version, governance_json) VALUES "
                "('legacy-doc', 'clinic-a', 'guide.txt', 'hash', 's3://raw', 's3://normalized', "
                "'legacy', '1', 'embed', 'chunker', '{}')"
            )
        )
    assert upgrade_database(engine) == ["0001", "0002", "0003", "0004", "0005", "0006", "0007", "0008", "0009"]
    with engine.connect() as connection:
        row = connection.execute(text("SELECT tenant_id, owner_id FROM inference_jobs WHERE job_id = 'old-job'")).one()
    assert row == (None, None)
    with engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM rag_ingestions")).scalar_one() == 0
        assert connection.execute(text("SELECT COUNT(*) FROM rag_sources")).scalar_one() == 0
