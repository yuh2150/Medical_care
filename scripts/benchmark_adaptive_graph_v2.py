"""Fresh topic-disjoint source-finding comparison. These are weak qrels, not clinical reasoning gold."""

import asyncio
import json
import math
import time
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from medical_ai.knowledge_graph.application.path_validation import complete_path_context
from medical_ai.rag.application.adaptive_graph import AdaptiveGraphRetriever
from medical_ai.rag.application.graph_retrieval import GraphHybridRetriever
from medical_ai.rag.application.medical_query import MedicalQueryProcessor
from medical_ai.rag.application.ranking_metrics import ranking_metrics
from medical_ai.rag.application.retrieval import ContextBuilder, HybridRetriever
from medical_ai.rag.evaluation.graph_metrics import source_cluster_intervals
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint


def fresh_cases():
    # None of these source families occur in retrieval_benchmark_v2.json.
    topics = [
        ("anemia", "anemia", "thiếu máu", "development"),
        ("diarrhea", "diarrhea", "tiêu chảy", "development"),
        ("allergy", "allergy", "dị ứng", "development"),
        ("gerd", "gastroesophageal reflux disease", "trào ngược dạ dày thực quản", "holdout"),
        ("copd", "chronic obstructive pulmonary disease", "bệnh phổi tắc nghẽn mạn tính", "holdout"),
        ("osteoarthritis", "osteoarthritis", "thoái hóa khớp", "holdout"),
        ("flu", "influenza", "cúm", "holdout"),
    ]
    cases = []
    for source, en, vi, split in topics:
        for i, question in enumerate(
            [
                f"Find a MedlinePlus overview of {en}",
                f"Tìm tài liệu MedlinePlus về {vi}",
                f"What are the symptoms of {en}?",
                f"Triệu chứng của {vi} là gì?",
                f"What are risk factors for {en}?",
                f"Yếu tố nguy cơ của {vi}",
                f"Information about treatment of {en}",
                f"Thông tin điều trị {vi}",
            ]
        ):
            cases.append(
                {
                    "case_id": f"fresh-{source}-{i}",
                    "source": "medline-" + source,
                    "relevant_sources": ["medline-" + source],
                    "family": source,
                    "split": split,
                    "question": question,
                }
            )
    old = json.loads(Path("configs/retrieval_benchmark_v2.json").read_text(encoding="utf-8"))
    if {c["source"] for c in cases} & {s for f in old["families"] for s in f["sources"]}:
        raise ValueError("Fresh benchmark contains an already evaluated source family")
    return cases


async def run(attached, output, cases):
    from medical_ai.rag.domain.models import RetrievalFilters

    runtime, graph, scope = attached["runtime"], attached["graph"], attached["snapshot"].scope
    filters = RetrievalFilters(tenant_id=scope.tenant_id)
    document_ids = {d["source_id"]: d["document_id"] for d in runtime["checkpoint"]["documents"]}
    processor = MedicalQueryProcessor()
    context = ContextBuilder(max_chunks=10, token_budget=1000, max_chunks_per_document=1)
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

    async def observe(case, mode, weight):
        started = time.perf_counter()
        query = processor.process(case["question"])
        trace = None
        pairs = 0
        if mode == "dense":
            values = await runtime["dense"].search(query=query.dense_query, filters=filters, limit=30)
        elif mode == "bm25":
            values = await runtime["sparse"].search(query=query.lexical_query, filters=filters, limit=30)
        elif mode in {"hybrid", "hybrid_rerank"}:
            values = await hybrid.search(query=query, filters=filters)
        elif mode == "graph_rag":
            values, trace = await GraphHybridRetriever(
                dense=runtime["dense"], sparse=runtime["sparse"], graph=graph, graph_weight=weight, timeout=60
            ).search_with_trace(query=query, filters=filters)
        else:
            values, trace = await AdaptiveGraphRetriever(
                dense=runtime["dense"], graph=graph, enabled=True, timeout=60, graph_weight=weight
            ).search_with_trace(query=query, filters=filters)
        raw_graph = sum("graph" in c.retrieval_sources for c in values)
        if mode in {"hybrid_rerank", "graph_rag"} and values:
            pairs = min(30, len(values))
            values = await runtime["reranker"].rerank(query=query.normalized, candidates=values[:30], limit=pairs)
        values = complete_path_context(context.build(values))
        return {
            **case,
            "mode": mode,
            **ranking_metrics([c.document_id for c in values], {document_ids[case["source"]]}, k=5),
            "latency_ms": (time.perf_counter() - started) * 1000,
            "reranker_pairs": pairs,
            "graph_candidate_hits": raw_graph,
            "graph_context_hits": sum("graph" in c.retrieval_sources for c in values),
            "support_path_lengths": [len(path) for c in values for path in c.metadata.get("graph_support_paths", [])],
            "ranked_chunk_ids": [c.chunk_id for c in values],
            "trace": trace,
        }

    development = []
    for weight in (0.0, 0.25, 0.5):
        rows = [await observe(c, "adaptive_graph", weight) for c in cases if c["split"] == "development"]
        development.append({"weight": weight, "mrr": mean(r["mrr"] for r in rows), "rows": rows})
        print(f"Fresh graph development weight {weight}", flush=True)
    weight = min(development, key=lambda v: (-v["mrr"], v["weight"]))["weight"]
    selection = {
        "graph_weight": weight,
        "selection_split": "development",
        "holdout_used_for_selection": False,
        "graph_snapshot": str(attached["root"]),
        "production_default_enabled": False,
    }
    (output / "selected.json").write_text(json.dumps(selection, indent=2))
    holdout = [c for c in cases if c["split"] == "holdout"]
    modes = ["dense", "bm25", "hybrid", "hybrid_rerank", "graph_rag", "adaptive_graph"]
    rows = []
    for i, case in enumerate(holdout):
        shift = i % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            rows.append(await observe(case, mode, weight))
        (output / "observations.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        print(f"Fresh graph holdout {i + 1}/{len(holdout)}", flush=True)
    metrics = {}
    for mode in modes:
        subset = [r for r in rows if r["mode"] == mode]
        latency = sorted(r["latency_ms"] for r in subset)
        metrics[mode] = {k: mean(r[k] for r in subset) for k in ("mrr", "recall_at_k", "ndcg_at_k")}
        metrics[mode].update(
            latency_p50_ms=median(latency),
            latency_p95_ms=latency[math.ceil(0.95 * len(latency)) - 1],
            graph_hit_rate=mean(r["graph_candidate_hits"] > 0 for r in subset),
            reranker_pairs=sum(r["reranker_pairs"] for r in subset),
            paid_api_calls=0,
            monetary_cost=None,
        )
    report = {
        "metrics": metrics,
        "selection": selection,
        "development": development,
        "holdout_queries": len(holdout),
        "holdout_source_families": 4,
        "source_cluster_intervals": source_cluster_intervals(rows),
        "interval_limitation": "Only four holdout source clusters; narrow topic coverage cannot establish clinical generalization",
        "rows": rows,
        "scope": "New bilingual source-finding weak qrels; incomplete document judgments, not independent clinical multi-hop gold",
        "faithfulness": None,
        "citation_accuracy": None,
        "answer_correctness": None,
        "clinical_approvals": 0,
        "generation_calls": runtime["llm"].calls,
        "graph_rag_default_enabled": False,
    }
    assert runtime["llm"].calls == 0
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    for task in ("KG-012", "KG-013", "KG-015"):
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(path), str(output / "selected.json"), *state["tasks"][task]["evidence"]],
            details={"fresh_source_finding": metrics},
            blockers=[
                "Weak source-finding measured; independent clinical multi-hop and approved serving evaluation still required."
            ],
        )
    update_graph_checkpoint(fresh_graph_rag_evaluation=str(path), graph_rag_default_enabled=False)
    print(json.dumps(metrics), flush=True)


def main():
    import torch

    from scripts.graph_runtime import attach_graph

    torch.set_num_threads(4)
    path = Path("configs/retrieval_benchmark_fresh_v3.json")
    cases = fresh_cases()
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != cases:
        raise ValueError("Fresh benchmark frozen configuration changed")
    path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    seal = Path("artifacts/evidence/knowledge_graph/fresh-retrieval-consumption.json")
    if seal.exists():
        raise ValueError(
            "Benchmark already consumed. Keep its result as regression and create new independent evaluation for tuning."
        )
    attached = attach_graph()
    output = Path("artifacts/evidence/knowledge_graph/fresh_retrieval") / uuid4().hex
    output.mkdir(parents=True)
    pinned = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in (
            Path(__file__),
            path,
            Path("src/medical_ai/rag/application/adaptive_graph.py"),
            attached["root"] / "snapshot.json",
        )
    }
    seal.write_text(json.dumps({"output": str(output), "frozen_artifacts": pinned}, indent=2))
    try:
        asyncio.run(run(attached, output, cases))
    finally:
        attached["store"].close()


if __name__ == "__main__":
    main()
