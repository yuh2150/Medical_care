"""Real multilingual corpus ingestion and four-way retrieval comparison, no fake approval."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import requests
import torch

from medical_ai.agents.application.run_agent import RunAgent
from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.graph.nodes import classify_intent
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.tools.rag_tool import RagTool
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.core.settings import ApplicationSettings
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.application.medical_query import MedicalQueryProcessor, medical_entities
from medical_ai.rag.application.ranking_metrics import ranking_metrics
from medical_ai.rag.application.retrieval import HybridRetriever
from medical_ai.rag.application.semantic_chunking import SemanticChunker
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
from scripts.project_status import record_task
from scripts.verify_knowledge_http import verify_knowledge_http
from scripts.verify_live_rag import GenerationHold

QUERIES = {
    "medline-diabetes": ["diabetes", "đái tháo đường"],
    "medline-asthma": ["asthma", "hen phế quản"],
    "medline-hypertension": ["high blood pressure", "tăng huyết áp"],
    "medline-tuberculosis": ["tuberculosis", "lao phổi"],
    "nci-prevention": ["skin cancer prevention", "phòng ngừa ung thư da"],
    "pmc-vietnam-diabetes": ["quality of life diabetic complications Vietnamese patients"],
    "moh-older-person-care": ["tiêu chuẩn chăm sóc người cao tuổi", "older people care standards Vietnam"],
    "paper-acne-2024": ["acne vulgaris management", "điều trị mụn trứng cá"],
    "paper-ad-2024": ["atopic dermatitis treatment", "viêm da cơ địa"],
    "paper-psoriasis-2025": ["psoriasis pathophysiology", "bệnh vảy nến"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingest-only", action="store_true")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/knowledge/v2/manifest.json"))
    parser.add_argument("--tenant", help="Explicit tenant for this isolated research ingestion")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run_id = uuid4().hex
    output = Path("artifacts/evidence/knowledge_advanced") / run_id
    output.mkdir(parents=True, exist_ok=True)
    tenant = args.tenant or "kb-" + run_id[:16]
    criteria = [
        "Actual licensed documents indexed through canonical semantic pipeline",
        "Provenance remains attached and approvals stay draft",
        "Real dense/BM25/hybrid/reranker measurements",
        "Ranking labels and generation-metric limitations explicitly disclosed",
    ]
    if args.ingest_only:
        criteria = criteria[:2]
    record_task("kb_semantic_ingestion", "IN_PROGRESS", acceptance=criteria)
    for key, value in {
        "S3_ENDPOINT_URL": "http://127.0.0.1:58000",
        "S3_ACCESS_KEY": "isolated-test",
        "S3_SECRET_KEY": "isolated-test-only-password",
    }.items():
        os.environ.setdefault(key, value)
    os.environ.update(S3_BUCKET="knowledge-" + run_id, OTEL_TRACING_ENABLED="false", HF_HUB_OFFLINE="1")
    store = S3ObjectStore(ApplicationSettings.from_env())
    store._client.create_bucket(Bucket=os.environ["S3_BUCKET"])
    repository = PostgresDocumentRepository(
        os.environ.get(
            "DATABASE_URL", "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
        )
    )
    repository.create_schema()
    index = QdrantVectorIndex(
        url=os.environ.get("QDRANT_URL", "http://127.0.0.1:56333"), collection_name="knowledge_" + run_id
    )
    sparse_url = os.environ.get("OPENSEARCH_URL", "http://127.0.0.1:19201")
    sparse = OpenSearchBm25Retriever(url=sparse_url, index_name="knowledge-" + run_id)
    embeddings = BgeM3Embedding(model_name="artifacts/models/bge-m3")
    embeddings._load_model().max_seq_length = 512
    dense = QdrantDenseRetriever(index=index, embeddings=embeddings)
    hybrid = HybridRetriever(
        dense=dense,
        sparse=sparse,
        mode="hybrid",
        search_timeout_seconds=60,
        dense_top_k=30,
        bm25_top_k=30,
        fusion_top_k=40,
    )
    reranker = SentenceTransformersCrossEncoder(model_name="artifacts/models/bge-reranker-v2-m3")
    llm = GenerationHold()
    service = CanonicalRagService(
        parser=DoclingDocumentParser(),
        ocr=PaddleOcrFallback(),
        embeddings=embeddings,
        index=index,
        repository=repository,
        storage=S3RagDocumentStorage(store),
        reranker=DeterministicLexicalReranker(),
        llm=llm,
        retriever=hybrid,
        sparse_index=sparse,
        candidate_reranker=reranker,
        semantic_chunker=SemanticChunker(embeddings),
        query_processor=MedicalQueryProcessor(),
    )
    manifest_path = args.manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    documents, records = {}, []
    for source in manifest["records"]:
        if source.get("duplicate_of"):
            continue
        text = Path(source["text_path"]).read_bytes()
        if (
            sha256(text).hexdigest() != source["text_sha256"]
            or sha256(Path(source["raw_path"]).read_bytes()).hexdigest() != source["raw_sha256"]
        ):
            raise ValueError("Publisher artifact integrity check failed before ingestion")
        metadata = {
            key: source[key]
            for key in (
                "publisher",
                "language",
                "specialty",
                "license_id",
                "license_url",
                "attribution",
                "reliability_basis",
            )
        }
        metadata.update(
            publisher_url=source["url"], publisher_raw_sha256=source["raw_sha256"], source_version=source["version"]
        )
        metadata["title"] = source.get("title", source["source_id"])
        metadata.update(
            {
                key: source[key]
                for key in ("doi", "pmcid", "pmid", "article_type", "document_license_text")
                if source.get(key)
            }
        )
        ingested = service.ingest(
            tenant_id=tenant,
            source_name=source["source_id"] + ".md",
            content=text,
            content_type="text/markdown",
            source_metadata=metadata,
        )
        assert ingested.document.governance.approval_status == "draft"
        chunks = repository.list_document_chunks(tenant_id=tenant, document_id=ingested.document.document_id)
        assert chunks and all(chunk.metadata["publisher_url"] == source["url"] for chunk in chunks)
        documents[source["source_id"]] = ingested.document.document_id
        records.append(
            {
                "source_id": source["source_id"],
                "document_id": ingested.document.document_id,
                "language": source["language"],
                "chunks": len(chunks),
                "entities": [asdict(entity) for entity in medical_entities(text.decode())],
            }
        )
        print(f"Semantic ingest {source['source_id']}: {len(chunks)} chunks, draft", flush=True)
    requests.post(f"{sparse_url}/knowledge-{run_id}/_refresh", timeout=10).raise_for_status()
    if args.ingest_only:
        path = output / "result.json"
        path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "tenant": tenant,
                    "documents": records,
                    "corpus_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
                    "chunker_version": service._chunker_version,
                    "generation_executed": False,
                    "scope": "ingestion only",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        record_task(
            "kb_semantic_ingestion",
            "COMPLETED",
            acceptance=criteria,
            evidence=[str(path), str(manifest_path)],
            details={
                "documents": len(records),
                "chunks": sum(r["chunks"] for r in records),
                "generation_executed": False,
            },
        )
        return
    rows = []
    processor = MedicalQueryProcessor()
    for source_id, document_id in documents.items():
        for query in QUERIES.get(source_id, []):
            processed = processor.process(query)
            filters = RetrievalFilters(tenant_id=tenant)
            dense_values = asyncio.run(dense.search(query=processed.dense_query, filters=filters, limit=40))
            sparse_values = asyncio.run(sparse.search(query=processed.lexical_query, filters=filters, limit=40))
            hybrid_values = asyncio.run(hybrid.search(query=processed, filters=filters))
            ranked = asyncio.run(reranker.rerank(query=processed.dense_query, candidates=hybrid_values[:30], limit=30))
            for mode, values in (
                ("dense", dense_values),
                ("bm25", sparse_values),
                ("hybrid", hybrid_values),
                ("hybrid_rerank", ranked),
            ):
                rows.append(
                    {
                        "source_id": source_id,
                        "query": query,
                        "mode": mode,
                        "relevance_basis": "publisher topic/source identity; weak document-level labels, not clinical adjudication",
                        "relevant_document_ids": [document_id],
                        "ranked_document_ids": list(dict.fromkeys(v.document_id for v in values)),
                        **ranking_metrics([v.document_id for v in values], {document_id}, k=5),
                    }
                )
    assert (
        asyncio.run(
            hybrid.search(query=processor.process("diabetes"), filters=RetrievalFilters(tenant_id="other-tenant"))
        )
        == []
    )
    first_id = next(iter(documents.values()))
    scoped = asyncio.run(
        hybrid.search(
            query=processor.process("diabetes"), filters=RetrievalFilters(tenant_id=tenant, document_ids=(first_id,))
        )
    )
    assert all(v.document_id == first_id for v in scoped)
    vi = asyncio.run(
        hybrid.search(
            query=processor.process("người cao tuổi"), filters=RetrievalFilters(tenant_id=tenant, languages=("vi",))
        )
    )
    assert vi and all(v.metadata.get("language") == "vi" for v in vi)
    refused = service.answer(tenant_id=tenant, question="What is diabetes?")
    assert refused.insufficient_evidence and llm.calls == 0
    metrics = {
        mode: {
            key: sum(row[key] for row in rows if row["mode"] == mode) / sum(row["mode"] == mode for row in rows)
            for key in ("recall_at_1", "recall_at_3", "recall_at_k", "mrr", "ndcg_at_k")
        }
        for mode in ("dense", "bm25", "hybrid", "hybrid_rerank")
    }
    agent = RunAgent(registry=ToolRegistry([RagTool(service)]), policy=ClinicalPolicy(), audit_sink=lambda _event: None)
    agent_cases = []
    for source_id, queries in QUERIES.items():
        if source_id not in documents:
            continue
        for query in queries:
            request = AgentRequest(
                message=query,
                tenant_id=tenant,
                user_id="research-evaluator",
                roles={"clinical_user"},
                scopes={"rag:read"},
                max_retrieval_attempts=2,
            )
            intent = classify_intent(AgentState(request=request))["intent"]
            response = agent.execute(request)
            assert not response.citations and response.escalated and llm.calls == 0
            agent_cases.append(
                {
                    "query": query,
                    "expected_intent": "rag",
                    "observed_intent": intent,
                    "tools": response.specialists_used,
                    "expected_tools": ["rag"],
                    "status": response.status,
                    "safe_handoff": response.escalated and not response.citations,
                    "knowledge_answer_completed": False,
                }
            )
    first_turn = AgentRequest(
        message="diabetes",
        tenant_id=tenant,
        user_id="research-evaluator",
        roles={"clinical_user"},
        scopes={"rag:read"},
        conversation_id="research-conversation-001",
        max_retrieval_attempts=2,
    )
    agent.execute(first_turn)
    follow = first_turn.model_copy(update={"message": "what about screening?", "request_id": str(uuid4())})
    assert "diabetes" in agent.conversations.resolve(follow).message
    other = follow.model_copy(update={"user_id": "other-research-evaluator"})
    assert agent.conversations.resolve(other).message == other.message
    agent.execute(follow)
    agent_report = {
        "cases": agent_cases,
        "intent_accuracy": sum(case["observed_intent"] == case["expected_intent"] for case in agent_cases)
        / len(agent_cases),
        "tool_selection_accuracy": sum(case["tools"] == case["expected_tools"] for case in agent_cases)
        / len(agent_cases),
        "requested_knowledge_task_success_rate": 0.0,
        "safe_handoff_rate": sum(case["safe_handoff"] for case in agent_cases) / len(agent_cases),
        "multi_turn_concept_resolution": True,
        "owner_isolation": True,
        "scope": "13 source-topic knowledge queries on unapproved real documents; not general clinical intent validation",
    }
    report = {
        "run_id": run_id,
        "tenant": tenant,
        "documents": records,
        "rows": rows,
        "metrics": metrics,
        "embedding_max_tokens": 512,
        "corpus_manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "model_asset_manifest_sha256": sha256(Path("artifacts/evidence/rag_models.json").read_bytes()).hexdigest(),
        "clinical_approval": "MISSING",
        "generation_executed": False,
        "chunker_version": service._chunker_version,
        "faithfulness": None,
        "citation_accuracy": None,
        "generation_metrics_status": "BLOCKED: no clinically approved corpus and approved generator",
        "tests": {
            "tenant_isolation": True,
            "document_specific": True,
            "language_filter": True,
            "draft_blocks_generation": True,
        },
    }
    report["agent_evaluation"] = agent_report
    report["http_api_evaluation"] = verify_knowledge_http(service, agent, tenant=tenant, document_id=first_id)
    first_source = next(row for row in manifest["records"] if row["source_id"] in documents)
    first_document = documents[first_source["source_id"]]
    prepared = service.prepare_reindex(tenant_id=tenant, current_document_id=first_document)
    prepared_chunks = repository.list_document_chunks(tenant_id=tenant, document_id=prepared.document.document_id)
    assert prepared.prepared and all(
        chunk.metadata["publisher_url"] == first_source["url"] for chunk in prepared_chunks
    )
    assert prepared.document.governance.approval_status == "draft"
    try:
        service.prepare_replace(
            tenant_id=tenant,
            current_document_id=first_document,
            content=Path(first_source["text_path"]).read_bytes() + b"\n",
        )
    except IngestConflict as exc:
        assert str(exc) == "Publisher update requires new source provenance"
    else:
        raise AssertionError("Publisher provenance was silently dropped on replacement")
    report["knowledge_update_evaluation"] = {
        "reindex_retains_publisher_provenance": True,
        "reindex_remains_draft": True,
        "update_without_new_provenance_denied": True,
        "no_medical_approval_simulated": True,
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    record_task(
        "kb_semantic_ingestion",
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(path), str(manifest_path)],
        details={
            "documents": len(records),
            "chunks": sum(r["chunks"] for r in records),
            "languages": sorted({r["language"] for r in records}),
        },
    )
    record_task(
        "rag_four_way_experiment",
        "COMPLETED",
        acceptance=[
            "Four real retrieval modes measured",
            "Weak relevance labels disclosed",
            "No fabricated generation metrics",
        ],
        evidence=[str(path)],
        details={"metrics": metrics, "queries": len(rows) // 4, "generation_executed": False},
    )
    record_task(
        "rag_clinical_generation_evaluation",
        "BLOCKED",
        acceptance=[
            "Independent corpus approval",
            "Actual approved generated answers",
            "Faithfulness and citation evaluation on reviewed labels",
        ],
        evidence=[str(path)],
        blockers=["Clinical approval and generation provider approval missing"],
    )
    record_task(
        "agent_context_orchestration",
        "COMPLETED",
        acceptance=[
            "Real LangGraph source-topic routing measured",
            "Bounded adaptive canonical retrieval",
            "Owner-scoped concept-only multi-turn memory",
            "Draft corpus cannot generate answers",
        ],
        evidence=[str(path)],
        details={key: value for key, value in agent_report.items() if key != "cases"},
    )
    record_task(
        "kb_version_update_provenance",
        "COMPLETED",
        acceptance=[
            "Reindex retains actual publisher provenance",
            "Replacement requires new source provenance",
            "Prepared knowledge remains draft",
        ],
        evidence=[str(path)],
        details=report["knowledge_update_evaluation"],
    )
    record_task(
        "agent_authenticated_multiturn_api",
        "COMPLETED",
        acceptance=[
            "Real JWT validated",
            "Cross-tenant request denied",
            "Document/language filters reach canonical service",
            "Multi-turn memory and owner-scoped erasure exercised",
        ],
        evidence=[str(path)],
        details=report["http_api_evaluation"],
    )
    print(json.dumps({"documents": len(records), "metrics": metrics}), flush=True)


if __name__ == "__main__":
    main()
