from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from sqlalchemy import create_engine

from medical_ai.rag.application.reliability import RagRetrievalUnavailable
from medical_ai.rag.application.retrieval import ContextBuilder, HybridRetriever, QueryProcessor
from medical_ai.rag.domain.models import RetrievalCandidate, RetrievalFilters, RetrievedChunk
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from tests.rag.test_canonical_runtime import build_service

CONTENT = b"Dermatology melanoma treatment guidance with specialist review and documented evidence."
CHANGED = b"Updated dermatology melanoma guidance with documented clinical evidence."


def _candidate(number: int) -> RetrievalCandidate:
    return RetrievalCandidate(chunk_id=f"chunk-{number}", document_id="doc", tenant_id="clinic-a",
                              content="synthetic", dense_rank=number + 1)


def test_hybrid_caps_backend_results_and_context_budget():
    class Oversized:
        def __init__(self):
            self.received = []

        async def search(self, *, query, filters, limit):
            self.received.append(limit)
            return [_candidate(number) for number in range(1000)]

    dense, sparse = Oversized(), Oversized()
    retriever = HybridRetriever(dense=dense, sparse=sparse, mode="hybrid",
                                dense_top_k=7, bm25_top_k=5, fusion_top_k=4)
    result = asyncio.run(retriever.search(query=QueryProcessor().process("synthetic"),
                                          filters=RetrievalFilters(tenant_id="clinic-a")))
    assert len(result) == 4 and dense.received == [7] and sparse.received == [5]
    with pytest.raises(ValueError):
        HybridRetriever(dense=dense, sparse=sparse, mode="hybrid", dense_top_k=1000)
    with pytest.raises(ValueError):
        ContextBuilder(max_chunks=1000)


def test_hybrid_timeout_cancels_pending_task_and_returns_no_partial_result():
    cancelled = Event()

    class Slow:
        async def search(self, **_):
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

    class Fast:
        async def search(self, **_):
            return [_candidate(1)]

    retriever = HybridRetriever(dense=Slow(), sparse=Fast(), mode="hybrid",
                                search_timeout_seconds=0.1)
    with pytest.raises(TimeoutError):
        asyncio.run(retriever.search(query=QueryProcessor().process("synthetic"),
                                     filters=RetrievalFilters(tenant_id="clinic-a")))
    assert cancelled.is_set()


def test_db_validation_failure_fails_closed_without_llm(monkeypatch):
    service = build_service()
    service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=CONTENT)
    monkeypatch.setattr(service._repository, "get_ready_chunks",
                        lambda **_: (_ for _ in ()).throw(RuntimeError("private DB detail")))
    monkeypatch.setattr(service._llm, "complete", lambda **_: pytest.fail("LLM must not receive unverified context"))
    with pytest.raises(RagRetrievalUnavailable) as exc:
        service.answer(tenant_id="clinic-a", question="melanoma")
    assert "private DB detail" not in str(exc.value)


def test_concurrent_promotion_and_retirement_suppress_in_flight_old_response(tmp_path, monkeypatch):
    service = build_service()
    database = tmp_path / "rag-concurrency.db"
    engine = create_engine(f"sqlite:///{database}", connect_args={"check_same_thread": False})
    repository = PostgresDocumentRepository(f"sqlite:///{database}", engine=engine)
    repository.create_schema()
    service._repository = repository
    old = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=CONTENT).document
    new = service.prepare_replace(tenant_id="clinic-a", current_document_id=old.document_id,
                                  content=CHANGED).document
    started, release = Event(), Event()

    def complete(**_):
        started.set()
        assert release.wait(5)
        return "old version answer"

    monkeypatch.setattr(service._llm, "complete", complete)
    with ThreadPoolExecutor(max_workers=2) as pool:
        future = pool.submit(service.answer, tenant_id="clinic-a", question="melanoma treatment")
        assert started.wait(5)
        assert service.promote_prepared(tenant_id="clinic-a", document_id=new.document_id,
                                        expected_revision=1, actor_id="admin-1")
        assert service.retire_version(tenant_id="clinic-a", document_id=old.document_id,
                                      actor_id="admin-1", reason_code="superseded")
        release.set()
        result = future.result(timeout=5)
    assert result.insufficient_evidence and not result.contexts and not result.citations
    assert "old version answer" not in result.answer


def test_parallel_reads_preserve_tenant_and_current_version(tmp_path, monkeypatch):
    service = build_service()
    database = tmp_path / "rag-load.db"
    engine = create_engine(f"sqlite:///{database}", connect_args={"check_same_thread": False})
    repository = PostgresDocumentRepository(f"sqlite:///{database}", engine=engine)
    repository.create_schema()
    service._repository = repository
    document = service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=CONTENT).document
    chunk = repository.list_document_chunks(tenant_id="clinic-a", document_id=document.document_id)[0]
    monkeypatch.setattr(service._index, "search", lambda **_: [RetrievedChunk(chunk=chunk, score=0.9)])
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: service.answer(tenant_id="clinic-a", question="melanoma"), range(24)))
    assert all(result.contexts and {item.chunk.document_id for item in result.contexts} == {document.document_id}
               for result in results)
    assert service.answer(tenant_id="clinic-b", question="melanoma").insufficient_evidence


def test_llm_timeout_reports_safe_stage_without_answer(monkeypatch):
    service = build_service()
    service.ingest(tenant_id="clinic-a", source_name="guide.txt", content=CONTENT)

    class Observer:
        def __init__(self):
            self.stages = []

        def stage(self, **kwargs):
            self.stages.append(kwargs)

        def observe(self, **_):
            pass

        def issue(self, **_):
            pass

        def filtered(self, **_):
            pass

    observer = Observer()
    service._retrieval_observer = observer
    monkeypatch.setattr(service._llm, "complete", lambda **_: (_ for _ in ()).throw(TimeoutError("secret")))
    with pytest.raises(RagRetrievalUnavailable) as exc:
        service.answer(tenant_id="clinic-a", question="melanoma")
    assert "secret" not in str(exc.value)
    assert any(stage["name"] == "llm" and stage["status"] == "timeout" for stage in observer.stages)
