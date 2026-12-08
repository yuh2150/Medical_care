"""Descriptive diagnosis of the already-consumed benchmark; never a tuning input."""

import json
from collections import Counter
from pathlib import Path
from uuid import uuid4

from medical_ai.knowledge_graph.application.seeds import EntitySeedResolver
from medical_ai.knowledge_graph.application.terminology import DraftTerminologyIndex
from medical_ai.knowledge_graph.domain.models import Assertion, Concept
from scripts.knowledge_graph_status import update_graph_checkpoint
from scripts.project_status import record_task


def main():
    path = Path("artifacts/evidence/knowledge_graph/benchmarks/c612d6636de64007ab167fd85d9df395/result.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    root = Path("artifacts/evidence/knowledge_graph/runs") / report["selected"]["graph_scope"]["snapshot_id"]
    graph = json.loads((root / "result.json").read_text(encoding="utf-8"))
    documents = json.loads(Path(graph["checkpoint_path"]).read_text(encoding="utf-8"))["documents"]
    source_documents = {r["source_id"]: r["document_id"] for r in documents}
    assertions = [
        Assertion.model_validate(r) for r in json.loads((root / "assertions.json").read_text(encoding="utf-8"))
    ]
    assertion_docs = {a.evidence.document_id for a in assertions}
    concepts = [Concept.model_validate(r) for r in json.loads((root / "concepts.json").read_text(encoding="utf-8"))]
    aliases = {}
    for row in json.loads((root / "mentions-for-independent-review.json").read_text(encoding="utf-8")):
        aliases.setdefault(row["local_concept_id"], set()).add(row["prediction"]["surface"])
    resolver = EntitySeedResolver(
        concepts,
        mention_aliases=aliases,
        terminology=DraftTerminologyIndex(
            json.loads(Path(graph["draft_terminology_registry"]).read_text(encoding="utf-8"))
        ),
        active_ids={c.concept_id for a in assertions for c in (a.subject, a.object)},
    )
    dense = {r["case_id"]: r for r in report["rows"] if r["mode"] == "dense"}
    hybrid = {r["case_id"]: r for r in report["rows"] if r["mode"] == "hybrid_rerank"}
    rows = []
    for row in report["rows"]:
        if row["mode"] != "graph_rag":
            continue
        seeds = resolver.resolve(row["question"], tenant_id=graph["scope"]["tenant_id"])
        sources = row["relevant_sources"]
        coverage = [s for s in sources if source_documents[s] in assertion_docs]
        rows.append(
            {
                "case_id": row["case_id"],
                "question": row["question"],
                "no_graph_candidate_after_fusion": row["graph_candidate_hits"] == 0,
                "graph_candidates_removed_by_context": row["graph_candidate_hits"] > 0
                and row["graph_context_hits"] == 0,
                "expected_sources_with_any_assertion": coverage,
                "direct_seed_count": len(seeds),
                "graph_mrr": row["mrr"],
                "dense_mrr": dense[row["case_id"]]["mrr"],
                "hybrid_control_mrr": hybrid[row["case_id"]]["mrr"],
                "graph_equals_hybrid_context": row["ranked_chunk_ids"] == hybrid[row["case_id"]]["ranked_chunk_ids"],
                "missing_hit_observations": (["expected_source_has_no_assertions"] if not coverage else [])
                + (["no_direct_entity_seed"] if not seeds else []),
                "unobserved_causes": "Original report lacks pre-fusion backend candidates, bridge text and timeout trace; cannot assign causal misses to them",
            }
        )
    result = {
        "source_report": str(path),
        "queries": len(rows),
        "no_graph_hit": sum(r["no_graph_candidate_after_fusion"] for r in rows),
        "mrr_regressions_vs_dense": sum(r["graph_mrr"] < r["dense_mrr"] for r in rows),
        "graph_identical_to_hybrid_context": sum(r["graph_equals_hybrid_context"] for r in rows),
        "miss_observations": dict(
            Counter(t for r in rows if r["no_graph_candidate_after_fusion"] for t in r["missing_hit_observations"])
        ),
        "rows": rows,
        "used_for_selection": False,
        "interpretation": "Paired hybrid control isolates combined BM25/fusion/reranker effects from graph additions; this report cannot isolate each of those stages without new development ablations",
    }
    output = Path("artifacts/evidence/knowledge_graph/failure_diagnosis") / uuid4().hex
    output.mkdir(parents=True)
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    record_task(
        "kg_old_retrieval_diagnosis",
        "COMPLETED",
        acceptance=["Only descriptive old-result analysis", "Unobserved causes remain unknown"],
        evidence=[str(path)],
        details={k: v for k, v in result.items() if k != "rows"},
    )
    update_graph_checkpoint(old_graph_failure_diagnosis=str(path))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
