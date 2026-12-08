"""Exercise the canonical RAG adapters on isolated real services and licensed NCI text."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import requests
import torch

from medical_ai.core.settings import ApplicationSettings
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.application.retrieval import HybridRetriever, QueryProcessor
from medical_ai.rag.application.services import CanonicalRagService
from medical_ai.rag.domain.models import IngestConflict, RetrievalFilters
from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from medical_ai.rag.infrastructure.parsers.docling_parser import DoclingDocumentParser
from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from medical_ai.rag.infrastructure.retrieval.cross_encoder import SentenceTransformersCrossEncoder
from medical_ai.rag.infrastructure.retrieval.opensearch_index import OpenSearchBm25Retriever
from medical_ai.rag.infrastructure.retrieval.qdrant_index import QdrantDenseRetriever, QdrantVectorIndex
from medical_ai.rag.infrastructure.retrieval.reranker import DeterministicLexicalReranker
from medical_ai.rag.infrastructure.storage.s3_documents import S3RagDocumentStorage
from scripts.live_http_fault import delayed_opensearch
from scripts.project_status import record_task


class GenerationHold:
    """Enforce the actual missing approval dependency, never a fake generator."""

    def __init__(self):
        self.calls = 0

    def complete(self, *, prompt: str) -> str:
        self.calls += 1
        raise PermissionError("Clinical knowledge/provider approval missing")


def main() -> None:
    torch.set_num_threads(4)
    run_id = uuid4().hex
    tenant = "nci-" + run_id[:16]
    output = Path("artifacts/evidence/live_rag") / run_id
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        S3_ENDPOINT_URL="http://127.0.0.1:58000",
        S3_ACCESS_KEY="isolated-test",
        S3_SECRET_KEY="isolated-test-only-password",
        S3_BUCKET="rag-test-" + run_id,
        OTEL_TRACING_ENABLED="false",
        HF_HUB_OFFLINE="1",
    )
    criteria = [
        "Real NCI corpus through Docling, BGE, S3, PostgreSQL, Qdrant and OpenSearch",
        "Real hybrid fusion and BGE reranking",
        "Retry/update preparation/delete/tenant tests on actual services",
        "Unapproved corpus blocked before generation",
    ]
    record_task("rag_live_adapters", "IN_PROGRESS", acceptance=criteria)
    store = S3ObjectStore(ApplicationSettings.from_env())
    store._client.create_bucket(Bucket=os.environ["S3_BUCKET"])
    storage = S3RagDocumentStorage(store)
    repository = PostgresDocumentRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    repository.create_schema()
    index = QdrantVectorIndex(url="http://127.0.0.1:56333", collection_name="nci_" + run_id)
    sparse = OpenSearchBm25Retriever(url="http://127.0.0.1:58001", index_name="nci-" + run_id)
    embeddings = BgeM3Embedding(model_name="artifacts/models/bge-m3")
    embeddings._load_model().max_seq_length = 512
    dense = QdrantDenseRetriever(index=index, embeddings=embeddings)
    retriever = HybridRetriever(dense=dense, sparse=sparse, mode="hybrid", search_timeout_seconds=60)
    reranker = SentenceTransformersCrossEncoder(model_name="artifacts/models/bge-reranker-v2-m3")
    llm = GenerationHold()
    service = CanonicalRagService(
        parser=DoclingDocumentParser(),
        ocr=PaddleOcrFallback(),
        embeddings=embeddings,
        index=index,
        repository=repository,
        storage=storage,
        reranker=DeterministicLexicalReranker(),
        candidate_reranker=reranker,
        retriever=retriever,
        sparse_index=sparse,
        llm=llm,
        knowledge_classification="restricted",
    )
    manifest = json.loads(Path("artifacts/corpus/nci_pdq_v1/manifest.json").read_text())
    ingests = []
    for source in manifest["sources"]:
        path = Path(source["local_path"])
        result = service.ingest(
            tenant_id=tenant,
            source_name=path.with_suffix(".md").name,
            content=path.read_bytes(),
            content_type="text/markdown",
        )
        ingests.append(result)
        print(f"Ingested {path.stem}: {result.chunks_indexed} chunks", flush=True)
    requests.post(f"http://127.0.0.1:58001/nci-{run_id}/_refresh", timeout=10).raise_for_status()
    query = QueryProcessor().process("What are the main types of skin cancer?")
    candidates = asyncio.run(retriever.search(query=query, filters=RetrievalFilters(tenant_id=tenant)))
    assert candidates and any("dense" in c.retrieval_sources for c in candidates)
    assert any("bm25" in c.retrieval_sources for c in candidates)
    ranked = asyncio.run(reranker.rerank(query=query.dense_query, candidates=candidates[:12], limit=5))
    assert ranked and all(c.reranker_score is not None for c in ranked)
    wrong_tenant = asyncio.run(retriever.search(query=query, filters=RetrievalFilters(tenant_id="other-tenant")))
    assert wrong_tenant == []
    source = Path(manifest["sources"][0]["local_path"])
    repeated = service.ingest(tenant_id=tenant, source_name=source.with_suffix(".md").name, content=source.read_bytes())
    assert repeated.deduplicated
    # Fault injection only at the real storage boundary; retry must persist real data.
    original = storage.put_normalized
    failed_once = False

    def interrupted(**kwargs):
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            raise TimeoutError("injected storage interruption")
        return original(**kwargs)

    with patch.object(storage, "put_normalized", side_effect=interrupted):
        try:
            service.ingest(tenant_id=tenant + "-retry", source_name="retry.md", content=source.read_bytes())
        except TimeoutError:
            pass
        else:
            raise AssertionError("Fault was not observed")
        recovered = service.ingest(tenant_id=tenant + "-retry", source_name="retry.md", content=source.read_bytes())
    assert recovered.chunks_indexed > 0 and storage.exists(recovered.document.normalized_uri)
    current = ingests[0].document
    revision = repository.get_source(tenant_id=tenant, source_name=current.source_name)[1]
    replacement = service.prepare_replace(
        tenant_id=tenant,
        current_document_id=current.document_id,
        content=source.read_bytes() + b"\n\nSource attribution: National Cancer Institute.\n",
    )
    requests.post(f"http://127.0.0.1:58001/nci-{run_id}/_refresh", timeout=10).raise_for_status()
    try:
        service.promote_prepared(
            tenant_id=tenant,
            document_id=replacement.document.document_id,
            expected_revision=revision,
            actor_id="integration-test",
        )
    except IngestConflict as exc:
        assert str(exc) == "Document governance blocks promotion"
    else:
        raise AssertionError("Unreviewed real knowledge was promoted")
    assert repository.get_source(tenant_id=tenant, source_name=current.source_name)[0] == current.document_id
    assert service.retire_version(
        tenant_id=tenant,
        document_id=replacement.document.document_id,
        actor_id="integration-test",
        reason_code="test_logical_delete",
    )
    assert repository.is_retired(tenant_id=tenant, document_id=replacement.document.document_id)
    # Cleanup only the test replacement's tenant-bound indexes; raw data is retained.
    index.delete_document(tenant_id=tenant, document_id=replacement.document.document_id)
    sparse.delete_document(tenant_id=tenant, document_id=replacement.document.document_id)
    requests.post(f"http://127.0.0.1:58001/nci-{run_id}/_refresh", timeout=10).raise_for_status()
    assert index.list_document_chunk_ids(tenant_id=tenant, document_id=replacement.document.document_id) == []
    assert sparse.list_document_chunk_ids(tenant_id=tenant, document_id=replacement.document.document_id) == []
    answer = service.answer(tenant_id=tenant, question=query.dense_query)
    assert answer.insufficient_evidence and not answer.citations and llm.calls == 0
    timeout_observed = False
    with delayed_opensearch() as (proxy_url, forwarded):
        timeout_sparse = OpenSearchBm25Retriever(url=proxy_url, index_name="nci-" + run_id, timeout_seconds=0.2)
        try:
            asyncio.run(
                timeout_sparse.search(query=query.lexical_query, filters=RetrievalFilters(tenant_id=tenant), limit=5)
            )
        except requests.exceptions.Timeout:
            timeout_observed = True
        assert forwarded.wait(timeout=5), "Timeout proxy must have forwarded the real OpenSearch query"
    assert timeout_observed
    evidence = {
        "run_id": run_id,
        "services": {
            "postgres": "127.0.0.1:55434",
            "minio": "127.0.0.1:58000",
            "qdrant": "127.0.0.1:56333",
            "opensearch": "127.0.0.1:58001",
        },
        "documents": [{"id": r.document.document_id, "chunks": r.chunks_indexed} for r in ingests],
        "hybrid_candidates": len(candidates),
        "reranked": [asdict(c) for c in ranked],
        "tests": {
            "tenant_isolation": True,
            "ingest_idempotency": True,
            "storage_failure_retry": True,
            "replace_preparation": True,
            "draft_promotion_denied": True,
            "logical_delete_prepared_version": True,
            "index_cleanup": True,
            "real_http_timeout": timeout_observed,
            "draft_generation_blocked": True,
        },
        "generation_executed": False,
        "timeout_fault_method": "delaying loopback HTTP proxy forwarding a real OpenSearch search, 0.2s read timeout",
        "citation_e2e_passed": False,
        "clinical_approval": "MISSING",
        "provider_approval": "MISSING",
    }
    path = output / "result.json"
    path.write_text(json.dumps(evidence, indent=2, default=str), encoding="utf-8")
    record_task(
        "rag_live_adapters",
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(path)],
        details={
            "documents": len(ingests),
            "chunks": sum(r.chunks_indexed for r in ingests),
            "tests": evidence["tests"],
        },
    )
    record_task(
        "rag_generation_citation_release",
        "BLOCKED",
        acceptance=[
            "Reviewed real corpus",
            "Approved provider",
            "Actual generated cited answer passes canonical validation",
        ],
        evidence=[str(path)],
        blockers=["Clinical corpus approval missing", "Approved generation endpoint/model missing"],
        details={"generation_executed": False, "citation_e2e_passed": False},
    )
    record_task(
        "rag_real_corpus_promotion",
        "BLOCKED",
        acceptance=["Independent real-corpus approval", "Approved version promotes and old version is inaccessible"],
        evidence=[str(path)],
        blockers=["Real corpus remains draft; no clinical reviewer approval available"],
    )
    print(json.dumps({k: v for k, v in evidence.items() if k != "reranked"}), flush=True)


if __name__ == "__main__":
    main()
