from __future__ import annotations

import os

import pytest

from medical_ai.rag.domain.models import DocumentRecord
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository


@pytest.mark.integration
def test_postgres_document_metadata_round_trip():
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip("TEST_POSTGRES_URL is not configured")
    repository = PostgresDocumentRepository(database_url)
    repository.create_schema()
    document = DocumentRecord(
        document_id="00000000-0000-0000-0000-000000000001",
        tenant_id="integration-test",
        source_name="fixture.txt",
        source_hash="a" * 64,
        raw_uri="s3://medicalcare/rag/raw/fixture.txt",
        normalized_uri="s3://medicalcare/rag/normalized/fixture.json",
        parser_name="docling",
        parser_version="test",
        embedding_model="BAAI/bge-m3",
        chunker_version="token-window-v1",
    )
    repository.upsert_document(document)
    assert repository.get_document(document_id=document.document_id) == document
