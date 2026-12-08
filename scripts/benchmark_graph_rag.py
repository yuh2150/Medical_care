"""Measured research-only graph retrieval, never clinical approval or generated QA."""

import asyncio
import json
import math
import time
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

import torch

from medical_ai.knowledge_graph.application.path_validation import complete_path_context
from medical_ai.rag.application.agentic_retrieval import AdaptiveEvidenceRetriever
from medical_ai.rag.application.graph_retrieval import GraphHybridRetriever
from medical_ai.rag.application.medical_query import MedicalQueryProcessor
from medical_ai.rag.application.ranking_metrics import ranking_metrics
from medical_ai.rag.application.retrieval import ContextBuilder, HybridRetriever
from medical_ai.rag.domain.models import RetrievalFilters
from medical_ai.rag.evaluation.benchmark import benchmark_cases
from medical_ai.rag.evaluation.graph_metrics import research_strata, source_cluster_intervals
from scripts.knowledge_graph_status import kg_task


async def run(runtime, graph, scope, cases, output):
    processor = MedicalQueryProcessor()
    filters = RetrievalFilters(tenant_id=scope.tenant_id)
    docs = {r["source_id"]: r["document_id"] for r in runtime["checkpoint"]["documents"]}
    hybrid = HybridRetriever(
        dense=runtime["dense"],
        sparse=runtime["sparse"],
        mode="hybrid",
        dense_top_k=30,
        bm25_top_k=30,
        fusion_top_k=30,
        rrf_k=20,
        search_timeout_seconds=60,
    )
    runtime["reranker"].include_title = True
    builder = ContextBuilder(max_chunks=10, token_budget=1000, max_chunks_per_document=1)

    async def observe(case, mode, weight):
        started = time.perf_counter()
        query = processor.process(case["question"])
        trace = None
        graph_hybrid = GraphHybridRetriever(
            dense=runtime["dense"], sparse=runtime["sparse"], graph=graph, graph_weight=weight, timeout=60
        )
        if mode == "dense":
            values = await runtime["dense"].search(query=query.dense_query, filters=filters, limit=30)
        elif mode == "hybrid_rerank":
            values = await hybrid.search(query=query, filters=filters)
        elif mode == "graph_rag":
            values = await graph_hybrid.search(query=query, filters=filters)
        else:
            values, trace = await AdaptiveEvidenceRetriever(graph_hybrid, timeout_seconds=60).search_with_trace(
                query=query, filters=filters
            )
        graph_candidate_hits = sum("graph" in value.retrieval_sources for value in values)
        pairs = 0
        if mode != "dense" and values:
            values = values[:30]
            pairs = len(values)
            values = await runtime["reranker"].rerank(query=query.normalized, candidates=values, limit=len(values))
        values = complete_path_context(builder.build(values))
        metrics = ranking_metrics([v.document_id for v in values], {docs[s] for s in case["relevant_sources"]}, k=5)
        return {
            **case,
            "mode": mode,
            **metrics,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "reranker_pairs": pairs,
            "graph_candidate_hits": graph_candidate_hits,
            "graph_context_hits": sum("graph" in value.retrieval_sources for value in values),
            "support_path_lengths": [
                len(path) for value in values for path in value.metadata.get("graph_support_paths", [])
            ],
            "trace": trace,
            "ranked_chunk_ids": [v.chunk_id for v in values],
            "generation_executed": False,
        }

    development = []
    for weight in (0.25, 0.5, 1.0):
        rows = [await observe(case, "graph_rag", weight) for case in cases["development"]]
        development.append({"weight": weight, "mrr": mean(r["mrr"] for r in rows), "rows": rows})
        print("Graph development weight " + str(weight) + " measured", flush=True)
    selected = min(development, key=lambda r: (-r["mrr"], r["weight"]))["weight"]
    selection = {
        "graph_weight": selected,
        "selection_split": "development",
        "holdout_metrics_used_for_selection": False,
        "benchmark_previously_executed": True,
        "promotion_eligible": False,
        "evaluation_protocol": "Fixed-weight development selection; repeated engineering regression on existing weak qrels, not a new independent clinical holdout",
        "draft_research_only": True,
        "graph_scope": scope.model_dump(mode="json"),
    }
    selected_path = output / "selected.json"
    selected_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    rows = []
    for i, case in enumerate(cases["holdout"], 1):
        modes = ["dense", "hybrid_rerank", "graph_rag", "agentic_graph_rag"]
        shift = i % 4
        for mode in modes[shift:] + modes[:shift]:
            rows.append(await observe(case, mode, selected))
        print(f"Graph holdout {i}/{len(cases['holdout'])}", flush=True)
    metrics = {}
    for mode in ["dense", "hybrid_rerank", "graph_rag", "agentic_graph_rag"]:
        subset = [r for r in rows if r["mode"] == mode]
        latency = sorted(r["latency_ms"] for r in subset)
        metrics[mode] = {
            key: mean(r[key] for r in subset)
            for key in ["recall_at_1", "recall_at_3", "recall_at_k", "mrr", "ndcg_at_k"]
        }
        metrics[mode].update(
            latency_p50_ms=median(latency),
            latency_p95_ms=latency[math.ceil(len(latency) * 0.95) - 1],
            reranker_pairs=sum(r["reranker_pairs"] for r in subset),
            external_paid_api_calls=0,
            monetary_cost=None,
        )
    report = {
        "scope": "Research retrieval on unapproved candidate graph; weak existing source-finding qrels, not clinical graph validation",
        "selected": selection,
        "development": development,
        "holdout_queries": len(cases["holdout"]),
        "metrics": metrics,
        "research_strata": research_strata(rows),
        "source_cluster_confidence_intervals": source_cluster_intervals(rows),
        "rows": rows,
        "graph_default_enabled": False,
        "clinical_approvals": 0,
        "faithfulness": None,
        "answer_correctness": None,
        "citation_accuracy": None,
        "reviewed_relation_f1": None,
        "reason": "Independent clinical/ontology annotations and approved generation provider unavailable",
        "baseline": "Dense retained; hybrid control has same original-title cross-encoder as graph modes",
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    assert runtime["llm"].calls == 0
    kg_task(
        "KG-015",
        "BLOCKED",
        evidence=[str(path), str(selected_path)],
        details={"research_metrics": metrics, "holdout_queries": len(cases["holdout"]), "graph_default_enabled": False},
        blockers=[
            "Real draft research comparison executed, but independently reviewed graph multi-hop labels and permitted generated QA evaluation are missing"
        ],
    )
    print(json.dumps({"research_metrics": metrics, "graph_default_enabled": False}), flush=True)


def main():
    torch.set_num_threads(4)
    from scripts.graph_runtime import attach_graph

    attached = attach_graph()
    root = attached["root"]
    snapshot, runtime, graph = attached["snapshot"], attached["runtime"], attached["graph"]
    cases = benchmark_cases(json.loads(Path("configs/retrieval_benchmark_v2.json").read_text(encoding="utf-8")))
    output = Path("artifacts/evidence/knowledge_graph/benchmarks") / uuid4().hex
    output.mkdir(parents=True)
    (output / "execution_fingerprints.json").write_text(
        json.dumps(
            {
                str(path): sha256(path.read_bytes()).hexdigest()
                for path in [
                    Path(__file__),
                    root / "snapshot.json",
                    Path("src/medical_ai/rag/application/graph_retrieval.py"),
                    Path("src/medical_ai/knowledge_graph/application/seeds.py"),
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    asyncio.run(run(runtime, graph, snapshot.scope, cases, output))
    attached["store"].close()


if __name__ == "__main__":
    main()
