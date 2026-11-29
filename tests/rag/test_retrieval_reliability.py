from __future__ import annotations

from dataclasses import replace

import pytest

from medical_ai.rag.application.lifecycle import LifecycleActor, RagLifecycle
from medical_ai.rag.application.reliability import RagRetrievalUnavailable
from medical_ai.rag.application.retrieval import HybridRetriever, reciprocal_rank_fusion
from medical_ai.rag.domain.models import RetrievalCandidate, RetrievedChunk
from tests.rag.test_canonical_runtime import build_service

CONTENT = b"Dermatology melanoma treatment guidance with specialist review and documented evidence."
CHANGED = b"Updated dermatology melanoma guidance with documented clinical evidence."


class Observer:
    def __init__(self):
        self.observations = []
        self.filters = []
        self.issues = []
        self.stages = []

    def observe(self, **kwargs):
        self.observations.append(kwargs)

    def filtered(self, **kwargs):
        self.filters.append(kwargs)

    def issue(self, **kwargs):
        self.issues.append(kwargs)

    def stage(self, **kwargs):
        self.stages.append(kwargs)


def _seed():
    service = build_service()
    document = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=CONTENT).document
    chunk = service._repository.list_document_chunks(tenant_id="clinic-a", document_id=document.document_id)[0]
    observer = Observer()
    service._retrieval_observer = observer
    return service, document, chunk, observer


def test_dense_uses_db_text_before_rerank_and_deduplicates(monkeypatch):
    service, document, chunk, observer = _seed()
    poisoned = replace(chunk, text="SECRET INDEX PAYLOAD")
    candidate = RetrievedChunk(chunk=poisoned, score=0.9)
    monkeypatch.setattr(service._index, "search", lambda **_: [candidate, candidate])
    seen = []
    original = service._reranker.rerank

    def rerank(**kwargs):
        seen.extend(kwargs["candidates"])
        return original(**kwargs)

    monkeypatch.setattr(service._reranker, "rerank", rerank)
    result = service.answer(tenant_id="clinic-a", question="melanoma treatment")
    assert result.contexts and {item.chunk.document_id for item in result.contexts} == {document.document_id}
    assert len(seen) == 1 and seen[0].chunk.text == chunk.text
    assert "SECRET INDEX PAYLOAD" not in result.answer + str(result.contexts)
    assert {entry["reason"] for entry in observer.filters} == {"duplicate"}
    assert {entry["kind"] for entry in observer.issues} == {"payload_mismatch"}


def test_hybrid_uses_db_context_and_canonical_no_acl_is_retrievable():
    service, document, chunk, _ = _seed()

    class Dense:
        async def search(self, **_):
            return [RetrievalCandidate(chunk_id=chunk.chunk_id, document_id=document.document_id,
                tenant_id="clinic-a", content="POISONED VECTOR TEXT", metadata=chunk.metadata, dense_rank=1)]

    class Sparse:
        async def search(self, **_):
            return [RetrievalCandidate(chunk_id=chunk.chunk_id, document_id=document.document_id,
                tenant_id="clinic-a", content="POISONED SEARCH TEXT", metadata=chunk.metadata, bm25_rank=1)]

    service._retriever = HybridRetriever(dense=Dense(), sparse=Sparse(), mode="hybrid")
    seen = []

    class Reranker:
        async def rerank(self, **kwargs):
            seen.extend(kwargs["candidates"])
            return kwargs["candidates"]

    service._candidate_reranker = Reranker()
    result = service.answer(tenant_id="clinic-a", question="melanoma treatment",
                            principal_ids=("user-1",), roles=("clinician",))
    assert result.contexts and seen[0].content == chunk.text
    assert result.contexts[0].chunk.text == chunk.text
    assert "POISONED" not in result.answer + str(result.contexts)


def test_authoritative_db_acl_and_pipeline_metadata_filter_candidates(monkeypatch):
    service, _, chunk, observer = _seed()
    service._repository.upsert_chunks([replace(chunk, metadata={**chunk.metadata, "acl": ["doctor"]})])
    candidate = RetrievedChunk(chunk=chunk, score=0.8)
    monkeypatch.setattr(service._index, "search", lambda **_: [candidate])
    denied = service.answer(tenant_id="clinic-a", question="melanoma", roles=("clinician",))
    allowed = service.answer(tenant_id="clinic-a", question="melanoma", roles=("doctor",))
    assert denied.insufficient_evidence and not denied.contexts
    assert allowed.contexts and allowed.contexts[0].chunk.metadata["acl"] == ["doctor"]
    stale = RetrievedChunk(chunk=replace(chunk, metadata={**chunk.metadata, "pipeline_version": "stale"}), score=0.8)
    monkeypatch.setattr(service._index, "search", lambda **_: [stale])
    assert service.answer(tenant_id="clinic-a", question="melanoma", roles=("doctor",)).insufficient_evidence
    assert {entry["reason"] for entry in observer.filters} >= {"acl_denied", "version_mismatch"}


def test_timeout_and_partial_hybrid_failure_never_fallback(monkeypatch):
    service, document, _, observer = _seed()
    monkeypatch.setattr(service._index, "search", lambda **_: (_ for _ in ()).throw(TimeoutError("patient PHI")))
    with pytest.raises(RagRetrievalUnavailable, match="temporarily unavailable") as exc:
        service.answer(tenant_id="clinic-a", question="melanoma")
    assert "patient PHI" not in str(exc.value)
    assert observer.observations[-1]["status"] == "timeout"

    class Dense:
        async def search(self, **_):
            return []

    class Sparse:
        async def search(self, **_):
            raise TimeoutError("private query")

    service._retriever = HybridRetriever(dense=Dense(), sparse=Sparse(), mode="hybrid")
    with pytest.raises(RagRetrievalUnavailable):
        service.answer(tenant_id="clinic-a", question="melanoma")
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt")[0] == document.document_id


def test_promotion_during_generation_discards_old_context(monkeypatch):
    service, old, _, observer = _seed()
    prepared = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                       content=CHANGED).document

    def promote(**_):
        assert service.promote_prepared(tenant_id="clinic-a", document_id=prepared.document_id,
                                        expected_revision=1, actor_id="admin-1")
        assert service.retire_version(tenant_id="clinic-a", document_id=old.document_id,
                                      actor_id="admin-1", reason_code="superseded")
        return "old answer"

    monkeypatch.setattr(service._llm, "complete", promote)
    result = service.answer(tenant_id="clinic-a", question="melanoma")
    assert result.insufficient_evidence and result.contexts == [] and result.citations == []
    assert "old answer" not in result.answer
    assert {entry["kind"] for entry in observer.issues} >= {"version_race"}
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt")[0] == prepared.document_id


def test_fusion_does_not_amplify_duplicates_or_merge_conflicting_identity():
    source = RetrievalCandidate(chunk_id="chunk", document_id="doc-a", tenant_id="clinic-a",
                                content="text", dense_rank=1)
    duplicate = replace(source, dense_rank=2)
    other = replace(source, document_id="doc-b", bm25_rank=1)
    assert len(reciprocal_rank_fusion([source, duplicate], [])) == 1
    assert reciprocal_rank_fusion([source], [other]) == []
    assert reciprocal_rank_fusion([replace(source, dense_rank=-60)], [])[0].fusion_score > 0


def test_reconciliation_reports_missing_and_duplicate_points_without_writes(monkeypatch):
    service, document, chunk, _ = _seed()
    flow = RagLifecycle(service, cursor_secret=b"test-secret")
    actor = LifecycleActor("admin-1", "clinic-a", True)
    original = service._index.list_document_chunk_ids
    monkeypatch.setattr(service._index, "list_document_chunk_ids",
                        lambda **kwargs: original(**kwargs) + [chunk.chunk_id])
    issues = flow.scan_page(actor=actor, tenant_id="clinic-a")["outcomes"][0]["issues"]
    assert "duplicate_qdrant_chunk" in issues
    monkeypatch.setattr(service._index, "list_document_chunk_ids", lambda **_: [])
    issues = flow.scan_page(actor=actor, tenant_id="clinic-a")["outcomes"][0]["issues"]
    assert "missing_vector" in issues
    assert service._repository.get_source(tenant_id="clinic-a", source_name="guide.txt")[0] == document.document_id


def test_invalid_score_is_filtered_before_rerank(monkeypatch):
    service, _, chunk, observer = _seed()
    monkeypatch.setattr(service._index, "search", lambda **_: [RetrievedChunk(chunk=chunk, score=float("nan"))])
    result = service.answer(tenant_id="clinic-a", question="melanoma")
    assert result.insufficient_evidence
    assert {entry["reason"] for entry in observer.filters} == {"invalid_score"}


def test_invalid_candidate_id_is_filtered_without_db_lookup(monkeypatch):
    service, _, chunk, observer = _seed()
    malformed = RetrievedChunk(chunk=replace(chunk, chunk_id="x" * 100), score=0.9)
    monkeypatch.setattr(service._index, "search", lambda **_: [malformed])
    assert service.answer(tenant_id="clinic-a", question="melanoma").insufficient_evidence
    assert {entry["reason"] for entry in observer.filters} == {"invalid_id"}


def test_prometheus_retrieval_metrics_have_only_bounded_safe_labels():
    from prometheus_client import generate_latest

    from medical_ai.platform.observability.rag_retrieval import PrometheusRagRetrievalObserver

    observer = PrometheusRagRetrievalObserver()
    observer.observe(mode="dense", status="timeout", seconds=0.01)
    observer.filtered(reason="db_rejected")
    observer.issue(kind="version_race")
    observer.stage(name="db_validate", status="timeout", seconds=0.01)
    rendered = generate_latest().decode()
    assert "medical_ai_rag_retrieval_seconds" in rendered
    assert 'reason="db_rejected"' in rendered
    assert 'kind="version_race"' in rendered
    assert 'stage="db_validate",status="timeout"' in rendered
    assert "patient-secret" not in rendered
