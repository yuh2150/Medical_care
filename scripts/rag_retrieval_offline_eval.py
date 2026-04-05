from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence

from src.rag.core.settings import RagSettings
from src.rag.database.postgres.session import rag_session_scope
from src.rag.repositories.chunks import ChunkRepository
from src.rag.retrievers.config import RetrievalConfig
from src.rag.retrievers.factory import build_retriever, retrieve_payloads
from src.rag.vectorstores.qdrant_store import QdrantVectorStore


@dataclass
class EvalCase:
    query: str
    relevant_document_ids: List[str]
    tenant_id: str = "default"


@dataclass
class EvalResult:
    config: Dict
    num_cases: int
    hit_at_k: float
    mrr: float
    avg_latency_ms: float
    p95_latency_ms: float


def _load_cases(path: Path) -> List[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases: List[EvalCase] = []
    for row in data:
        cases.append(
            EvalCase(
                query=str(row.get("query", "")),
                relevant_document_ids=[str(x) for x in row.get("relevant_document_ids", [])],
                tenant_id=str(row.get("tenant_id", "default")),
            )
        )
    return [c for c in cases if c.query and c.relevant_document_ids]


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    arr = sorted(values)
    idx = int(round((len(arr) - 1) * p))
    return float(arr[max(0, min(idx, len(arr) - 1))])


def _score_case(predicted_doc_ids: List[str], relevant_ids: List[str]) -> tuple[float, float]:
    relevant = set(relevant_ids)
    hit = 1.0 if any(pid in relevant for pid in predicted_doc_ids) else 0.0

    rr = 0.0
    for rank, pid in enumerate(predicted_doc_ids, start=1):
        if pid in relevant:
            rr = 1.0 / rank
            break
    return hit, rr


def evaluate_config(cases: List[EvalCase], cfg: RetrievalConfig, settings: RagSettings) -> EvalResult:
    vectors = QdrantVectorStore(settings.embedding_model_name)
    lexical_by_tenant: Dict[str, List[Dict]] = {}

    if cfg.use_bm25:
        tenants = sorted({c.tenant_id for c in cases})
        with rag_session_scope() as session:
            chunks = ChunkRepository(session)
            for tenant in tenants:
                rows = chunks.list_by_tenant(tenant, limit=max(settings.max_files, 1))
                lexical_by_tenant[tenant] = [
                    {
                        "document_id": r.document_id,
                        "chunk_id": r.chunk_id,
                        "source_uri": r.source_uri,
                        "text": r.text,
                    }
                    for r in rows
                ]

    hit_scores: List[float] = []
    rr_scores: List[float] = []
    latencies_ms: List[float] = []

    for case in cases:
        start = time.perf_counter()
        retriever = build_retriever(
            cfg,
            vectors=vectors,
            tenant_id=case.tenant_id,
            document_ids=None,
            lexical_rows=lexical_by_tenant.get(case.tenant_id),
            enable_reranker=False,
        )
        payloads = retrieve_payloads(retriever, case.query, limit=cfg.final_k)
        latency_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(latency_ms)

        predicted = [str(p.get("document_id", "")) for p in payloads if p.get("document_id")]
        hit, rr = _score_case(predicted, case.relevant_document_ids)
        hit_scores.append(hit)
        rr_scores.append(rr)

    return EvalResult(
        config=asdict(cfg),
        num_cases=len(cases),
        hit_at_k=float(mean(hit_scores)) if hit_scores else 0.0,
        mrr=float(mean(rr_scores)) if rr_scores else 0.0,
        avg_latency_ms=float(mean(latencies_ms)) if latencies_ms else 0.0,
        p95_latency_ms=_percentile(latencies_ms, 0.95),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline eval for retrieval config tuning.")
    parser.add_argument("--cases", required=True, help="Path to evaluation JSON file.")
    parser.add_argument("--output", default="artifacts/retrieval_eval.json", help="Output result JSON file.")
    args = parser.parse_args()

    cases = _load_cases(Path(args.cases))
    settings = RagSettings.from_config()

    base_cfg = RetrievalConfig.from_settings(settings)
    base_cfg_dict = asdict(base_cfg)
    candidates = [
        base_cfg,
        RetrievalConfig(**{**base_cfg_dict, "use_bm25": True, "use_hybrid": True, "dense_weight": 0.7, "bm25_weight": 0.3}),
        RetrievalConfig(**{**base_cfg_dict, "use_bm25": True, "use_hybrid": True, "dense_weight": 0.6, "bm25_weight": 0.4}),
    ]

    results = [asdict(evaluate_config(cases, cfg, settings)) for cfg in candidates]
    best = sorted(results, key=lambda r: (r["mrr"], r["hit_at_k"], -r["p95_latency_ms"]), reverse=True)[0]

    out = {
        "num_cases": len(cases),
        "results": results,
        "best": best,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
