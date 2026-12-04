from __future__ import annotations

from hashlib import sha256

import pytest

from medical_ai.rag.domain.models import DocumentRecord, IngestConflict, document_id_for
from tests.rag.test_canonical_runtime import build_service

TEXT_A = b"Dermatology melanoma treatment guidance with specialist review and documented evidence."
TEXT_B = b"Updated dermatology melanoma treatment guidance with different clinical evidence."


def test_partial_failure_is_not_retrieved_and_verified_repair_recovers(monkeypatch):
    service = build_service()
    repository = service._repository
    complete = repository.complete_ingest
    monkeypatch.setattr(repository, "complete_ingest", lambda **_: (_ for _ in ()).throw(RuntimeError("db down")))
    with pytest.raises(RuntimeError, match="db down"):
        service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    document_id = document_id_for(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    state = repository.get_ingest(document_id=document_id)
    assert state.status == "failed" and state.attempt_count == 1
    assert state.raw_uri and service._storage.exists(state.raw_uri)
    assert repository.get_document(document_id=document_id) is None
    assert service.answer(tenant_id="clinic-a", question="melanoma treatment").insufficient_evidence
    report = service.reconcile(tenant_id="clinic-a")
    assert report["dry_run"] and report["orphan_vectors"]
    assert any(issue["kind"] == "state_failed" for issue in report["issues"])
    with pytest.raises(PermissionError):
        service.reconcile(tenant_id="clinic-a", dry_run=False)
    monkeypatch.setattr(repository, "complete_ingest", complete)
    service.reconcile(tenant_id="clinic-a", dry_run=False, ownership_verified=True)
    assert repository.get_ingest(document_id=document_id).status == "indexed"
    assert service.answer(tenant_id="clinic-a", question="melanoma treatment").contexts


def test_duplicate_ingest_is_idempotent_and_current_version_only_is_retrieved():
    service = build_service()
    first = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    assert service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).deduplicated
    second = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_B)
    assert first.document.document_id != second.document.document_id
    assert second.prepared is True
    assert {item.chunk.document_id for item in service.answer(
        tenant_id="clinic-a", question="melanoma treatment",
    ).contexts} == {first.document.document_id}
    assert service.promote_prepared(tenant_id="clinic-a", document_id=second.document.document_id,
                                    expected_revision=1, actor_id="admin-1")
    result = service.answer(tenant_id="clinic-a", question="melanoma treatment")
    assert result.contexts
    assert {item.chunk.document_id for item in result.contexts} == {second.document.document_id}
    assert service.reconcile(tenant_id="clinic-a")["orphan_vectors"]
    with pytest.raises(IngestConflict, match="superseded"):
        service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)


def test_concurrent_source_updates_cannot_overwrite_newer_current_version():
    service = build_service()
    repository = service._repository
    old_id = document_id_for(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    outcome, token = repository.claim_ingest(
        document_id=old_id, tenant_id="clinic-a", source_name="guide.txt",
        source_hash=sha256(TEXT_A).hexdigest(), pipeline_version=service._pipeline_version,
    )
    assert outcome == "claimed" and token
    latest = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_B)
    stale = DocumentRecord(old_id, "clinic-a", "guide.txt", sha256(TEXT_A).hexdigest(),
                           "s3://medicalcare/rag/raw/stale", "s3://medicalcare/rag/normalized/stale",
                           "test", "1", "BAAI/bge-m3", "token-window-v1")
    assert not repository.complete_ingest(document=stale, chunks=[], token=token)
    assert repository.get_ingest(document_id=old_id).error_code == "VersionConflict"
    assert {item.chunk.document_id for item in service.answer(
        tenant_id="clinic-a", question="melanoma treatment",
    ).contexts} == {latest.document.document_id}


def test_failed_ingest_retries_are_finite_and_tenant_inspection_is_isolated(monkeypatch):
    service = build_service()
    monkeypatch.setattr(service._parser, "parse", lambda **_: (_ for _ in ()).throw(ValueError("parse failed")))
    for _ in range(3):
        with pytest.raises(ValueError, match="parse failed"):
            service.ingest(tenant_id="clinic-a", source_name="bad.txt", content=TEXT_A)
    with pytest.raises(IngestConflict, match="exhausted"):
        service.ingest(tenant_id="clinic-a", source_name="bad.txt", content=TEXT_A)
    assert service.reconcile(tenant_id="clinic-b")["issues"] == []
    report = service.reconcile(tenant_id="clinic-a")
    assert any(issue["kind"] == "state_failed" for issue in report["issues"])
    assert all("parse failed" not in str(issue) for issue in report["issues"])


def test_reconcile_detects_missing_storage_without_deleting_it():
    service = build_service()
    result = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    service._storage.items.pop(result.document.normalized_uri)
    before = dict(service._storage.items)
    report = service.reconcile(tenant_id="clinic-a")
    assert {issue["kind"] for issue in report["issues"]} == {"missing_normalized"}
    assert service._storage.items == before
    service.reconcile(tenant_id="clinic-a", dry_run=False, ownership_verified=True)
    assert service._storage.exists(result.document.normalized_uri)
    assert service._repository.get_ingest(document_id=result.document.document_id).status == "indexed"


def test_sparse_index_failure_leaves_dense_vector_invisible_until_repair():
    service = build_service()

    class Sparse:
        def __init__(self):
            self.fail = True
            self.ids = set()

        def upsert(self, candidate):
            if self.fail:
                raise ConnectionError("sparse unavailable")
            self.ids.add(candidate.chunk_id)

        def list_tenant_chunk_ids(self, *, tenant_id, limit):
            return list(self.ids)[:limit] if tenant_id == "clinic-a" else []

    sparse = Sparse()
    service._sparse_index = sparse
    with pytest.raises(ConnectionError):
        service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    assert service.answer(tenant_id="clinic-a", question="melanoma treatment").insufficient_evidence
    sparse.fail = False
    service.reconcile(tenant_id="clinic-a", dry_run=False, ownership_verified=True)
    assert service.answer(tenant_id="clinic-a", question="melanoma treatment").contexts
    assert not service.reconcile(tenant_id="clinic-a")["missing_sparse"]


def test_expired_processing_lease_recovers_from_verified_raw():
    from datetime import timedelta

    from sqlalchemy.orm import Session

    from medical_ai.rag.infrastructure.repositories.postgres import RagIngestRow, _now

    service = build_service()
    repository = service._repository
    document_id = document_id_for(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    outcome, token = repository.claim_ingest(
        document_id=document_id, tenant_id="clinic-a", source_name="guide.txt",
        source_hash=sha256(TEXT_A).hexdigest(), pipeline_version=service._pipeline_version,
    )
    assert outcome == "claimed"
    raw_uri = service._storage.put_raw(document_id=document_id, source_name="guide.txt",
                                        content=TEXT_A, content_type="text/plain")
    repository.record_ingest_artifacts(document_id=document_id, token=token, raw_uri=raw_uri)
    with Session(repository._engine) as session, session.begin():
        session.get(RagIngestRow, document_id).lease_expires_at = _now() - timedelta(seconds=1)
    service.reconcile(tenant_id="clinic-a", dry_run=False, ownership_verified=True)
    assert repository.get_ingest(document_id=document_id).status == "indexed"


def test_opensearch_bootstraps_required_mapping_before_first_write():
    from medical_ai.rag.domain.models import RetrievalCandidate
    from medical_ai.rag.infrastructure.retrieval.opensearch_index import OpenSearchBm25Retriever

    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

    class Session:
        def __init__(self):
            self.calls = []

        def put(self, url, *, json, timeout):
            self.calls.append((url, json))
            return Response()

    session = Session()
    index = OpenSearchBm25Retriever(url="http://unused", index_name="rag", session=session)
    candidate = RetrievalCandidate(chunk_id="chunk", document_id="doc", tenant_id="clinic-a", content="text")
    index.upsert(candidate)
    index.upsert(candidate)
    assert len(session.calls) == 3
    assert "review_status" in session.calls[0][1]["mappings"]["properties"]
    assert session.calls[1][0].endswith("/_doc/chunk")


def test_ingest_state_records_error_type_without_sensitive_message(monkeypatch, capsys):
    service = build_service()
    secret = "patient-private-path-123"
    monkeypatch.setattr(service._parser, "parse", lambda **_: (_ for _ in ()).throw(ValueError(secret)))
    with pytest.raises(ValueError):
        service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    document_id = document_id_for(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    state = service._repository.get_ingest(document_id=document_id)
    assert state.error_code == "ValueError"
    assert secret not in str(state)
    assert secret not in capsys.readouterr().out


def test_reconcile_rebuilds_missing_qdrant_point_only_after_verified_request():
    from qdrant_client.http import models as qmodels

    service = build_service()
    result = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    chunk_id = service._repository.list_chunk_ids(tenant_id="clinic-a", limit=10)[0]
    service._index._get_client().delete(
        collection_name=service._index._collection_name,
        points_selector=qmodels.PointIdsList(points=[chunk_id]), wait=True,
    )
    before = service.reconcile(tenant_id="clinic-a")
    assert before["orphan_chunks"] == [{"chunk_id": chunk_id}]
    assert service._repository.get_ingest(document_id=result.document.document_id).status == "indexed"
    service.reconcile(tenant_id="clinic-a", dry_run=False, ownership_verified=True)
    assert service.reconcile(tenant_id="clinic-a")["orphan_chunks"] == []


def test_runtime_pipeline_drift_fails_closed_and_is_reported():
    service = build_service()
    service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    service._pipeline_version = "new-runtime-version"
    assert service.answer(tenant_id="clinic-a", question="melanoma treatment").insufficient_evidence
    assert any(issue["kind"] == "pipeline_drift" for issue in service.reconcile(
        tenant_id="clinic-a",
    )["issues"])
