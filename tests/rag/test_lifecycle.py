from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pytest

from medical_ai.rag.application.lifecycle import LifecycleActor, RagLifecycle
from medical_ai.rag.domain.models import (
    ChunkRecord,
    ClinicalKnowledgeGovernance,
    DocumentRecord,
    IngestConflict,
    VectorRecord,
    document_id_for,
)
from tests.rag.test_canonical_runtime import build_service

TEXT_A = b"Dermatology melanoma treatment guidance with specialist review and documented evidence."
TEXT_B = b"Updated dermatology melanoma guidance with different recommendations and reviewed evidence."
TEXT_C = b"Third dermatology melanoma guideline with another clinical evidence revision."


def actor(tenant="clinic-a", allowed=True):
    return LifecycleActor(subject="admin-1", tenant_id=tenant, can_manage=allowed)


def lifecycle(service):
    return RagLifecycle(service, cursor_secret=b"test-only-cursor-secret")


def _legacy_fixture(service, *, content=TEXT_A, tenant="clinic-a", governed=False):
    document_id = document_id_for(tenant_id=tenant, source_name="guide.txt", content=content)
    raw_uri = service._storage.put_raw(document_id=document_id, source_name="guide.txt",
                                        content=content, content_type="text/plain")
    normalized_uri = service._storage.put_normalized(document_id=document_id, payload={"text": "fixture"})
    governance = (
        ClinicalKnowledgeGovernance(classification="synthetic", approval_status="approved")
        if governed else ClinicalKnowledgeGovernance()
    )
    document = DocumentRecord(document_id, tenant, "guide.txt", sha256(content).hexdigest(),
                              raw_uri, normalized_uri, "test", "1", "BAAI/bge-m3", "token-window-v1",
                              governance)
    service._repository.upsert_document(document)
    chunk = ChunkRecord("00000000-0000-0000-0000-000000000091", document_id, tenant,
                        "Melanoma evidence for clinicians", 0, 31,
                        {"pipeline_version": service._pipeline_version, "review_status": "PASS",
                         "knowledge_classification": "synthetic" if governed else None,
                         "approval_status": "approved" if governed else "draft",
                         "parser_version": "1", "embedding_version": "BAAI/bge-m3",
                         "chunker_version": "token-window-v1", "source_name": "guide.txt"})
    service._repository.upsert_chunks([chunk])
    service._index.upsert(records=[VectorRecord(chunk=chunk, vector=[1.0, 1.0, 1.0])])
    return document


def test_legacy_inventory_plan_blocks_unverified_ownership_and_sha():
    service = build_service()
    document = _legacy_fixture(service)
    flow = lifecycle(service)
    inventory = flow.legacy_inventory_page(actor=actor(), tenant_id="clinic-a")
    assert inventory["documents"] == [{"document_id": document.document_id, "status": "unverified"}]
    assert flow.plan_legacy_backfill(actor=actor(), tenant_id="clinic-a",
        document_id=document.document_id, declared_current_id="wrong")["status"] == "requires_manual_review"
    assert flow.plan_legacy_backfill(actor=actor("clinic-b"), tenant_id="clinic-b",
        document_id=document.document_id, declared_current_id=document.document_id)["status"] == "blocked"
    service._storage.items[document.raw_uri] = b"different sensitive content"
    plan = flow.plan_legacy_backfill(actor=actor(), tenant_id="clinic-a",
        document_id=document.document_id, declared_current_id=document.document_id)
    assert "sha_mismatch" in plan["issues"]
    with pytest.raises(PermissionError):
        flow.legacy_inventory_page(actor=actor(allowed=False), tenant_id="clinic-a")


def test_legacy_backfill_requires_plan_and_is_idempotent():
    service = build_service()
    document = _legacy_fixture(service, governed=True)
    flow = lifecycle(service)
    plan = flow.plan_legacy_backfill(actor=actor(), tenant_id="clinic-a",
        document_id=document.document_id, declared_current_id=document.document_id)
    assert plan["status"] == "ready"
    with pytest.raises(PermissionError):
        flow.backfill_legacy(actor=actor(), tenant_id="clinic-a",
            document_id=document.document_id, declared_current_id=document.document_id, plan_token="forged")
    first = flow.backfill_legacy(actor=actor(), tenant_id="clinic-a",
        document_id=document.document_id, declared_current_id=document.document_id,
        plan_token=plan["plan_token"])
    second = flow.backfill_legacy(actor=actor(), tenant_id="clinic-a",
        document_id=document.document_id, declared_current_id=document.document_id,
        plan_token=plan["plan_token"])
    assert first["status"] == "backfilled"
    assert second["status"] == "already_backfilled"
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (document.document_id, 1)


def test_staged_replace_promotion_and_retirement_keep_old_available():
    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    prepared = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                       content=TEXT_B)
    assert prepared.document.document_id != old.document_id
    assert {item.chunk.document_id for item in service.answer(
        tenant_id="clinic-a", question="melanoma treatment").contexts} == {old.document_id}
    assert service.promote_prepared(tenant_id="clinic-a", document_id=prepared.document.document_id,
                                    expected_revision=1, actor_id="admin-1")
    assert {item.chunk.document_id for item in service.answer(
        tenant_id="clinic-a", question="melanoma treatment").contexts} == {prepared.document.document_id}
    assert service.retire_version(tenant_id="clinic-a", document_id=old.document_id,
                                  actor_id="admin-1", reason_code="superseded")
    assert not service.retire_version(tenant_id="clinic-a", document_id=prepared.document.document_id,
                                      actor_id="admin-1", reason_code="current")
    assert not service._repository.get_ready_chunks(tenant_id="clinic-a",
        chunk_ids=[chunk.chunk_id for chunk in service._repository.list_document_chunks(
            tenant_id="clinic-a", document_id=old.document_id)])


def test_concurrent_promotions_cannot_overwrite_pointer():
    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    second = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                     content=TEXT_B).document
    third = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                    content=TEXT_C).document
    assert service.promote_prepared(tenant_id="clinic-a", document_id=second.document_id,
                                    expected_revision=1, actor_id="admin-1")
    assert not service.promote_prepared(tenant_id="clinic-a", document_id=third.document_id,
                                        expected_revision=1, actor_id="admin-1")
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (second.document_id, 2)


def test_failed_replace_and_reindex_leave_current_version(monkeypatch):
    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    original = service._embeddings.embed_documents
    monkeypatch.setattr(service._embeddings, "embed_documents",
                        lambda *_: (_ for _ in ()).throw(RuntimeError("embedding unavailable")))
    with pytest.raises(RuntimeError):
        service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id, content=TEXT_B)
    with pytest.raises(RuntimeError):
        service.prepare_reindex(tenant_id="clinic-a", current_document_id=old.document_id)
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (old.document_id, 1)
    monkeypatch.setattr(service._embeddings, "embed_documents", original)
    reindexed = service.prepare_reindex(tenant_id="clinic-a", current_document_id=old.document_id)
    assert reindexed.document.document_id != old.document_id
    assert {item.chunk.document_id for item in service.answer(
        tenant_id="clinic-a", question="melanoma treatment").contexts} == {old.document_id}


def test_reconciliation_keyset_cursor_resume_and_tampering():
    service = build_service()
    for number in range(5):
        service.ingest(tenant_id="clinic-a", source_name=f"guide-{number}.txt",
                       content=TEXT_A + str(number).encode())
    flow = lifecycle(service)
    cursor = None
    seen = []
    while True:
        page = flow.scan_page(actor=actor(), tenant_id="clinic-a", cursor=cursor, limit=2)
        assert page["dry_run"] is True
        seen.extend(item["document_id"] for item in page["outcomes"])
        cursor = page["checkpoint"]
        if cursor is None:
            break
    assert len(seen) == len(set(seen)) == 5
    first = flow.scan_page(actor=actor(), tenant_id="clinic-a", limit=2)
    with pytest.raises(ValueError, match="Invalid reconciliation cursor"):
        flow.scan_page(actor=actor(), tenant_id="clinic-a", cursor=first["checkpoint"] + "x", limit=2)
    with pytest.raises(PermissionError):
        flow.scan_page(actor=actor("clinic-b"), tenant_id="clinic-a", limit=2)


def test_governance_blocks_promotion():
    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    staged = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                     content=TEXT_B).document
    service._repository.upsert_document(replace(staged, governance=replace(staged.governance,
                                                                           review_status="REVIEW_REQUIRED")))
    with pytest.raises(IngestConflict, match="governance"):
        service.promote_prepared(tenant_id="clinic-a", document_id=staged.document_id,
                                 expected_revision=1, actor_id="admin-1")


def test_promotion_rejects_index_extras_and_chunk_metadata_drift(monkeypatch):
    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    staged = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                     content=TEXT_B).document
    actual = service._index.list_document_chunk_ids
    monkeypatch.setattr(service._index, "list_document_chunk_ids",
                        lambda **kwargs: actual(**kwargs) + ["unexpected-point"])
    with pytest.raises(IngestConflict, match="Dense index is inconsistent"):
        service.promote_prepared(tenant_id="clinic-a", document_id=staged.document_id,
                                 expected_revision=1, actor_id="admin-1")
    monkeypatch.setattr(service._index, "list_document_chunk_ids", actual)
    chunks = service._repository.list_document_chunks(tenant_id="clinic-a", document_id=staged.document_id)
    damaged = replace(chunks[0], metadata={**chunks[0].metadata, "pipeline_version": "wrong"})
    service._repository.upsert_chunks([damaged])
    with pytest.raises(IngestConflict, match="metadata is incomplete"):
        service.promote_prepared(tenant_id="clinic-a", document_id=staged.document_id,
                                 expected_revision=1, actor_id="admin-1")
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (old.document_id, 1)


def test_promotion_audit_failure_rolls_back_pointer():
    from sqlalchemy import event
    from sqlalchemy.orm import Session

    from medical_ai.rag.infrastructure.repositories.postgres import RagLifecycleAuditRow

    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    staged = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                     content=TEXT_B).document

    def fail_audit(session, *_):
        if any(isinstance(item, RagLifecycleAuditRow) for item in session.new):
            raise RuntimeError("audit insert unavailable")

    event.listen(Session, "before_flush", fail_audit)
    try:
        with pytest.raises(RuntimeError, match="audit insert unavailable"):
            service.promote_prepared(tenant_id="clinic-a", document_id=staged.document_id,
                                     expected_revision=1, actor_id="admin-1")
    finally:
        event.remove(Session, "before_flush", fail_audit)
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (old.document_id, 1)


def test_retired_and_prepared_states_are_distinct_in_reconciliation():
    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    staged = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                     content=TEXT_B).document
    flow = lifecycle(service)
    before = {item["document_id"]: item["status"] for item in flow.scan_page(
        actor=actor(), tenant_id="clinic-a",
    )["outcomes"]}
    assert before[staged.document_id] == "prepared"
    assert service.promote_prepared(tenant_id="clinic-a", document_id=staged.document_id,
                                    expected_revision=1, actor_id="admin-1")
    assert service.retire_version(tenant_id="clinic-a", document_id=old.document_id,
                                  actor_id="admin-1", reason_code="superseded")
    after = {item["document_id"]: item["status"] for item in flow.scan_page(
        actor=actor(), tenant_id="clinic-a",
    )["outcomes"]}
    assert after[old.document_id] == "retired"
    assert after[staged.document_id] == "active"


def test_reindex_promotes_new_generation_without_overwriting_active_points():
    service = build_service()
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A).document
    old_chunks = service._repository.list_document_chunks(tenant_id="clinic-a", document_id=old.document_id)
    staged = service.prepare_reindex(tenant_id="clinic-a", current_document_id=old.document_id).document
    new_chunks = service._repository.list_document_chunks(tenant_id="clinic-a", document_id=staged.document_id)
    assert {item.chunk_id for item in old_chunks}.isdisjoint({item.chunk_id for item in new_chunks})
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (old.document_id, 1)
    assert service.promote_prepared(tenant_id="clinic-a", document_id=staged.document_id,
                                    expected_revision=1, actor_id="admin-1")
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt") == (staged.document_id, 2)
    assert not service._repository.get_ready_chunks(tenant_id="clinic-a",
        chunk_ids=[item.chunk_id for item in old_chunks])


def test_expired_ingest_lease_fences_late_worker_completion():
    from datetime import timedelta

    from sqlalchemy.orm import Session

    from medical_ai.rag.infrastructure.repositories.postgres import RagIngestRow, _now

    service = build_service()
    repo = service._repository
    document_id = document_id_for(tenant_id="clinic-a", source_name="guide.txt", content=TEXT_A)
    _, old_token = repo.claim_ingest(document_id=document_id, tenant_id="clinic-a",
        source_name="guide.txt", source_hash=sha256(TEXT_A).hexdigest(),
        pipeline_version=service._pipeline_version)
    with Session(repo._engine) as session, session.begin():
        session.get(RagIngestRow, document_id).lease_expires_at = _now() - timedelta(seconds=1)
    _, new_token = repo.claim_ingest(document_id=document_id, tenant_id="clinic-a",
        source_name="guide.txt", source_hash=sha256(TEXT_A).hexdigest(),
        pipeline_version=service._pipeline_version)
    assert new_token and old_token != new_token
    assert not repo.record_ingest_artifacts(document_id=document_id, token=old_token, raw_uri="s3://wrong")
    assert not repo.fail_ingest(document_id=document_id, token=old_token, error_code="stale")
    assert repo.get_ingest(document_id=document_id).status == "processing"
