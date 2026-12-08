"""Real, split-frozen retrieval experiment. Never generates clinical answers."""

from __future__ import annotations

import asyncio
import itertools
import json
import time
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import mean
from uuid import uuid4

import torch

from medical_ai.rag.application.agentic_retrieval import AdaptiveEvidenceRetriever
from medical_ai.rag.application.medical_query import MedicalQueryProcessor
from medical_ai.rag.application.rank_blending import blend_reranking
from medical_ai.rag.application.ranking_metrics import ranking_metrics
from medical_ai.rag.application.retrieval import ContextBuilder, HybridRetriever, reciprocal_rank_fusion
from medical_ai.rag.domain.models import ProcessedQuery, RetrievalFilters
from medical_ai.rag.evaluation.benchmark import benchmark_cases, summarize_runs
from medical_ai.rag.infrastructure.retrieval.opensearch_index import OpenSearchBm25Retriever
from scripts.knowledge_runtime import attach_runtime
from scripts.project_status import record_task


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def process(question, expanded):
    value = MedicalQueryProcessor().process(question)
    return value if expanded else ProcessedQuery(value.original, value.normalized, value.normalized, value.normalized)


def context(values, config):
    return ContextBuilder(max_chunks=10, token_budget=1000, max_chunks_per_document=config["document_quota"]).build(
        values
    )


def fused(cache, config):
    key = (config["query_expansion"], config["title_boost"])
    dense, sparse = cache["raw"][key]
    k = config["retrieval_top_k"]
    return reciprocal_rank_fusion(dense[:k], sparse[:k], k=config["rrf_k"], limit=30)


def cached_rerank(cache, candidates, config):
    scores = cache["scores"][config["rerank_input"]]
    ranked = sorted(
        [replace(item, reranker_score=scores[item.chunk_id]) for item in candidates],
        key=lambda item: (-item.reranker_score, item.chunk_id),
    )
    return blend_reranking(candidates, ranked, weight=config["rerank_weight"], k=20, limit=30)


def score(values, case, documents):
    return ranking_metrics(
        [item.document_id for item in values], {documents[source] for source in case["relevant_sources"]}, k=5
    )


def grid():
    keys = (
        "query_expansion",
        "title_boost",
        "retrieval_top_k",
        "rrf_k",
        "rerank_input",
        "rerank_weight",
        "document_quota",
    )
    options = (
        (False, True),
        (1.0, 2.0),
        (10, 30),
        (20, 60),
        ("expanded_text", "original_text", "original_title"),
        (0.25, 0.5, 1.0),
        (1, 2),
    )
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*options)]


async def development_case(case, runtime, filters):
    cache = {"raw": {}, "scores": {}}
    pool = {}
    for expanded in (False, True):
        query = process(case["question"], expanded)
        dense = await runtime["dense"].search(query=query.dense_query, filters=filters, limit=60)
        for boost in (1.0, 2.0):
            sparse_adapter = OpenSearchBm25Retriever(
                url="http://127.0.0.1:58001",
                index_name="knowledge-" + runtime["checkpoint"]["run_id"],
                title_boost=boost,
            )
            sparse = await sparse_adapter.search(query=query.lexical_query, filters=filters, limit=60)
            cache["raw"][(expanded, boost)] = (dense, sparse)
            for top_k, rrf_k in itertools.product((10, 30), (20, 60)):
                values = reciprocal_rank_fusion(dense[:top_k], sparse[:top_k], k=rrf_k, limit=30)
                pool.update({item.chunk_id: item for item in values})
    values = list(pool.values())
    for variant in ("expanded_text", "original_text", "original_title"):
        reranker = runtime["reranker"]
        reranker.include_title = variant == "original_title"
        query = process(case["question"], variant == "expanded_text").dense_query
        ranked = await reranker.rerank(query=query, candidates=values, limit=len(values))
        cache["scores"][variant] = {item.chunk_id: item.reranker_score for item in ranked}
    return cache


async def observed_run(mode, case, runtime, filters, selected):
    query = process(case["question"], selected["query_expansion"])
    sparse = OpenSearchBm25Retriever(
        url="http://127.0.0.1:58001",
        index_name="knowledge-" + runtime["checkpoint"]["run_id"],
        title_boost=selected["title_boost"],
    )
    hybrid = HybridRetriever(
        dense=runtime["dense"],
        sparse=sparse,
        mode="hybrid",
        dense_top_k=selected["retrieval_top_k"],
        bm25_top_k=selected["retrieval_top_k"],
        fusion_top_k=30,
        rrf_k=selected["rrf_k"],
        search_timeout_seconds=60,
    )
    started = time.perf_counter()
    trace, pairs, embedding_calls = None, 0, 0
    if mode == "dense":
        values = await runtime["dense"].search(
            query=query.dense_query, filters=filters, limit=selected["retrieval_top_k"]
        )
        embedding_calls = 1
    elif mode == "bm25":
        values = await sparse.search(query=query.lexical_query, filters=filters, limit=selected["retrieval_top_k"])
    elif mode == "agentic":
        values, trace = await AdaptiveEvidenceRetriever(hybrid, timeout_seconds=60).search_with_trace(
            query=query, filters=filters
        )
        embedding_calls = len(trace["attempts"])
    else:
        values = await hybrid.search(query=query, filters=filters)
        embedding_calls = 1
    if mode in {"hybrid_rerank", "agentic"} and values:
        values = values[:30]
        pairs = len(values)
        reranker = runtime["reranker"]
        reranker.include_title = selected["rerank_input"] == "original_title"
        rerank_query = process(case["question"], selected["rerank_input"] == "expanded_text").dense_query
        ranked = await reranker.rerank(query=rerank_query, candidates=values, limit=len(values))
        values = blend_reranking(values, ranked, weight=selected["rerank_weight"], k=20, limit=30)
    values = context(values, selected)
    latency = (time.perf_counter() - started) * 1000
    documents = {row["source_id"]: row["document_id"] for row in runtime["checkpoint"]["documents"]}
    return {
        **case,
        "mode": mode,
        **score(values, case, documents),
        "latency_ms": latency,
        "ranked_document_ids": list(dict.fromkeys(item.document_id for item in values)),
        "ranked_chunk_ids": [item.chunk_id for item in values],
        "trace": trace,
        "cost": {"embedding_calls": embedding_calls, "reranker_pairs": pairs},
        "generation_executed": False,
    }


async def execute(output, runtime, cases, spec_hash):
    documents = {row["source_id"]: row["document_id"] for row in runtime["checkpoint"]["documents"]}
    if any(
        source not in documents for split in cases.values() for case in split for source in case["relevant_sources"]
    ):
        raise ValueError("Benchmark references a source not actually indexed")
    filters = RetrievalFilters(tenant_id=runtime["checkpoint"]["tenant"])
    caches = []
    ablations = []
    baseline = {
        "query_expansion": True,
        "title_boost": 2.0,
        "retrieval_top_k": 30,
        "rrf_k": 60,
        "rerank_input": "expanded_text",
        "rerank_weight": 1.0,
        "document_quota": 2,
    }
    for i, case in enumerate(cases["development"], 1):
        cache = await development_case(case, runtime, filters)
        caches.append(cache)
        candidates = fused(cache, baseline)
        versions = {"hybrid": candidates}
        versions.update(
            {
                variant: cached_rerank(cache, candidates, {**baseline, "rerank_input": variant})
                for variant in ("expanded_text", "original_text", "original_title")
            }
        )
        ablations.append(
            {
                "case_id": case["case_id"],
                "question": case["question"],
                "relevant_sources": case["relevant_sources"],
                "variants": {
                    key: {
                        **score(values, case, documents),
                        "top_documents": list(dict.fromkeys(item.document_id for item in values))[:5],
                        "top_chunk_ids": [item.chunk_id for item in values[:5]],
                    }
                    for key, values in versions.items()
                },
                "clinical_relevance_judgment": "NOT_REVIEWED; other documents may also be relevant",
            }
        )
        print(f"Development measured {i}/{len(cases['development'])}", flush=True)
    tuning = []
    for config in grid():
        scores = [
            score(context(cached_rerank(cache, fused(cache, config), config), config), case, documents)
            for cache, case in zip(caches, cases["development"], strict=True)
        ]
        tuning.append({"config": config, "metrics": {key: mean(row[key] for row in scores) for key in scores[0]}})
    # No holdout rankings have been executed or inspected when selection is frozen.
    tuning.sort(
        key=lambda row: (
            -row["metrics"]["mrr"],
            -row["metrics"]["ndcg_at_k"],
            -row["metrics"]["recall_at_k"],
            row["config"]["retrieval_top_k"],
            row["config"]["rerank_weight"],
            json.dumps(row["config"], sort_keys=True),
        )
    )
    selected = tuning[0]["config"]
    frozen = {
        "selected": selected,
        "development_metrics": tuning[0]["metrics"],
        "benchmark_sha256": spec_hash,
        "selection_split": "development",
        "holdout_seen_at_selection": False,
        "objective": "MRR then nDCG@5 then Recall@5; ties prefer smaller retrieval and lower reranking weight",
        "corpus_checkpoint": str(runtime["checkpoint_path"]),
        "corpus_manifest_sha256": runtime["checkpoint"]["corpus_manifest_sha256"],
    }
    selected_path = output / "selected.json"
    dump(selected_path, frozen)
    frozen_hash = sha256(selected_path.read_bytes()).hexdigest()
    dump(output / "development-grid.json", tuning)
    dump(output / "reranker-ablations.json", ablations)
    record_task(
        "rag_development_tuning",
        "COMPLETED",
        acceptance=[
            "Disjoint development/holdout topic groups",
            "Actual BGE, BM25 and cross-encoder ablations",
            "Configuration selected only on development and frozen before holdout",
        ],
        evidence=[str(selected_path), str(output / "development-grid.json"), str(output / "reranker-ablations.json")],
        details={"development_queries": len(cases["development"]), "configurations": len(tuning), "selected": selected},
    )
    rows = []
    # Warm models before measuring. Timings below execute real stage calls, not cached development rankings.
    for i, case in enumerate(cases["holdout"], 1):
        modes = ["dense", "bm25", "hybrid", "hybrid_rerank", "agentic"]
        shift = (i - 1) % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            rows.append(await observed_run(mode, case, runtime, filters, selected))
        print(f"Holdout measured {i}/{len(cases['holdout'])}", flush=True)
    if sha256(selected_path.read_bytes()).hexdigest() != frozen_hash:
        raise RuntimeError("Frozen selection changed during holdout")
    report = {
        "benchmark_sha256": spec_hash,
        "selected_sha256": frozen_hash,
        "selected": selected,
        "development_queries": len(cases["development"]),
        "holdout_queries": len(cases["holdout"]),
        "scope": "Weak source-finding labels; incomplete qrels, not medical QA or clinical relevance validation",
        "timing_scope": "Sequential warm local retrieval+context calls; mode order rotated, no generation",
        "metrics": summarize_runs(rows),
        "rows": rows,
        "generation_executed": False,
        "faithfulness": None,
        "answer_correctness": None,
        "citation_accuracy": None,
        "self_rag_generation_reflection": "NOT_ENABLED: no approved generator or evidence of clinical efficacy",
        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "index_checkpoint": str(runtime["checkpoint_path"]),
    }
    path = output / "holdout-result.json"
    dump(path, report)
    assert runtime["llm"].calls == 0
    record_task(
        "rag_expanded_holdout",
        "COMPLETED",
        acceptance=[
            "Five retrieval modes on the same unseen topic-group holdout",
            "No tuning after holdout",
            "Actual latency and compute counters retained",
            "No invented generation quality or monetary metrics",
        ],
        evidence=[str(path), str(selected_path), "configs/retrieval_benchmark_v2.json"],
        details={"holdout_queries": len(cases["holdout"]), "metrics": report["metrics"]},
    )
    print(json.dumps({"selected": selected, "metrics": report["metrics"]}), flush=True)


def main():
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    spec_path = Path("configs/retrieval_benchmark_v2.json")
    cases = benchmark_cases(json.loads(spec_path.read_text(encoding="utf-8")))
    output = Path("artifacts/evidence/retrieval_development") / uuid4().hex
    output.mkdir(parents=True)
    record_task("rag_development_tuning", "IN_PROGRESS", acceptance=["Actual split-frozen development experiment"])
    runtime = attach_runtime()
    asyncio.run(execute(output, runtime, cases, sha256(spec_path.read_bytes()).hexdigest()))


if __name__ == "__main__":
    main()
