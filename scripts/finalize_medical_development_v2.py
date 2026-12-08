"""Publish only measured v2 receipts. Full medical acceptance remains separate from engineering execution."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.project_status import record_task


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    state = read("AI_PROJECT_STATUS.json")
    kg = state["knowledge_graph"]
    held_path = Path(kg["fresh_medical_holdout"])
    held = read(held_path)
    graph_path = Path(kg["latest_draft_run"])
    graph = read(graph_path)
    retrieval_path = Path(kg["fresh_graph_rag_evaluation"])
    retrieval = read(retrieval_path)
    regression_path = next(Path(p) for p in state["tasks"]["full_regression"]["evidence"] if p.endswith("result.json"))
    regression = read(regression_path)
    if regression["acceptance"] != "PASS" or regression["counts"]["tests"] < 422:
        raise ValueError("Regression acceptance incomplete")
    if held["clinical_approvals"] or retrieval["generation_calls"] or graph["clinical_approvals"]:
        raise ValueError("Unexpected medical approval/generation claim")
    if retrieval["selection"]["graph_snapshot"] != str(graph_path.parent):
        raise ValueError("Retrieval and graph snapshots differ")
    source_result = read(graph["checkpoint_path"])
    manifest = Path("artifacts/knowledge/v2/manifest.json")
    if sha256(manifest.read_bytes()).hexdigest() != source_result["corpus_manifest_sha256"]:
        raise ValueError("Current corpus differs from graph/index snapshot")
    snapshot = read(graph_path.parent / "snapshot.json")
    if snapshot["corpus_manifest_sha256"] != source_result["corpus_manifest_sha256"]:
        raise ValueError("Graph corpus differs from indexed manifest")
    summary = {
        "executed_at": datetime.now(UTC).isoformat(),
        "medical_holdout": str(held_path),
        "medical_uncertainty": kg["fresh_medical_uncertainty"],
        "cross_store_synchronization": kg["latest_synchronization"],
        "fresh_retrieval": str(retrieval_path),
        "graph": str(graph_path),
        "regression": str(regression_path),
        "ner": held["ner"],
        "linking": held["linking"],
        "native_association": held["relation"],
        "retrieval_metrics": retrieval["metrics"],
        "graph_counts": graph["counts"],
        "graph_concepts": graph["concepts"],
        "graph_predicates": graph["predicate_counts"],
        "regression_counts": regression["counts"],
        "graph_rag_default_enabled": False,
        "clinical_approvals": 0,
        "generation_calls": 0,
        "dermatology_training": "SUSPENDED_BY_USER",
        "seven_type_en_vi_acceptance": "BLOCKED",
        "five_predicate_clinical_acceptance": "BLOCKED",
        "new_holdout_consumed_do_not_tune": True,
        "vi_dataset_blocker": "ViMedNER repository does not provide an explicit dataset reuse licence; article licence alone was not treated as dataset permission",
    }
    output = Path("artifacts/evidence/knowledge_graph/execution_v2") / uuid4().hex
    output.mkdir(parents=True)
    path = output / "result.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    technical = {
        "KG-004": [
            "Fresh English disease/phenotype F1 remains below 0.85 macro gate; seven entity types and Vietnamese unvalidated"
        ],
        "KG-005": [
            "Fresh supported MeSH accuracy remains below 0.90; source candidate coverage and abstention need further development with a new untouched evaluation"
        ],
        "KG-006": [
            "Native Association precision/F1 below gate; this oracle-entity experiment does not validate five canonical predicates"
        ],
        "KG-012": ["New weak source-finding comparison cannot demonstrate clinical multi-hop promotion acceptance"],
        "KG-013": ["Adaptive routing wired and protocol tested; clinical multi-turn task success remains unvalidated"],
        "KG-015": ["Model gates and independent clinical multi-hop/answer evaluation unmet"],
    }
    for task, blockers in technical.items():
        previous = state["tasks"][task]
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(path), *previous["evidence"]],
            details={**previous["details"], "measured_development_v2": summary},
            blockers=blockers
            + [
                "Independent medical EN/VI relation/reasoning labels and genuine approvals required; generation requires an authorized provider and approved corpus."
            ],
        )
    classification = kg.get("blocker_classification", {})
    for task, blockers in technical.items():
        classification.setdefault(task, {})["technical"] = blockers
    update_graph_checkpoint(
        execution_evidence=str(path),
        current_execution_document="docs/knowledge-graph-development-v2.md",
        blocker_classification=classification,
        measured_medical_v2={"ner": held["ner"], "linking": held["linking"], "relation": held["relation"]},
        graph_rag_default_enabled=False,
    )
    record_task(
        "kg_fresh_public_holdout_execution",
        "COMPLETED",
        acceptance=[
            "New public human annotations evaluated after freezing models",
            "No old-test tuning or medical approval",
            "Native annotation scope and failed gates explicitly reported",
        ],
        evidence=[str(held_path), "artifacts/benchmarks/fresh/biored/holdout-consumption.json"],
        details={"documents": held["documents"], "clinical_approvals": 0},
    )
    table = ["| Method | MRR | Recall@5 | nDCG@5 | p50 ms | p95 ms |", "|---|---:|---:|---:|---:|---:|"]
    for name, m in retrieval["metrics"].items():
        table.append(
            f"| {name} | {m['mrr']:.4f} | {m['recall_at_k']:.4f} | {m['ndcg_at_k']:.4f} | {m['latency_p50_ms']:.1f} | {m['latency_p95_ms']:.1f} |"
        )
    ner = held["ner"]
    linking = held["linking"]
    relation = held["relation"]["native_association"]
    note = f"""# Medical Knowledge Graph: development execution v2

Measured receipt: `{path.as_posix()}`. Historical evidence remains in the prior execution document.

## Implemented and measured

- Public BioRED/NCBI data rights and original offsets retained. PMID-disjoint train/development/new holdout;
  train/development versus new holdout text hashes checked. Frozen models, policies and source code hashes
  were recorded before accessing holdout labels. Upstream model pretraining overlap remains unknown.
- BiomedBERT Disease/Phenotype token NER trained on 981 documents, selected on 199 development documents.
  Three actual epochs, exact character offsets, overlapping token windows, nested cross-type ensemble.
- 20,709 normalized BGE-M3 MeSH vectors; lexical+dense candidates, local context, source abbreviation
  expansion, five-feature candidate ranking trained on training annotations. NIL isotonic calibration
  and threshold selection use separate document groups within development. Runtime models are checked JSON,
  not executable pickle. All linked concepts remain CANDIDATE or NIL, never automatically VERIFIED.
- Draft graph builder accepts the frozen NER/linker reports and preserves source/ontology version binding.
  PostgreSQL assertion storage and Neo4j projection remain isolated; no autonomous approval or graph writes.
- Opt-in adaptive relational routing, bounded retries, complete evidence paths, query/path coverage ranking,
  Dense fallback on missing paths/dependency/timeout. Graph flags remain false by default. LangGraph only
  probes its registered graph tool when both graph and RAG scopes are present. Topic grading is not clinical support.
- Corpus expanded through publisher rights gates; current corpus is indexed in a new isolated tenant.
  All source approval statuses remain draft. No automatic medical approval was performed.

## Fresh independent English annotation evaluation

100 BioRED holdout documents, 917 Disease/Phenotype mentions, same native scope for both NER methods:

| Measurement | Baseline | New model |
|---|---:|---:|
| Exact-span family F1 | {ner["gliner_disease_symptom_family"]["f1"]:.4f} | {ner["biomedical_family"]["f1"]:.4f} |
| Supported oracle MeSH accuracy | {linking["baseline"]["supported_accuracy"]:.4f} | {linking["semantic"]["supported_accuracy"]:.4f} |
| Accepted-link precision | {linking["baseline"]["accepted_precision"]:.4f} | {linking["semantic"]["accepted_precision"]:.4f} |

MeSH candidate Recall@64: {linking["candidate_recall_at_64"]:.4f}. Unsupported identifiers are not proof of clinical NIL.
English family F1 is not seven-type EN/VI macro F1. Linking accuracy remains below the 0.90 gate.

Native BioRED Association, oracle Chemical/Disease pairs: precision {relation["precision"]:.4f},
recall {relation["recall"]:.4f}, F1 {relation["f1"]:.4f}. This failed experiment stays outside canonical clinical assertion
construction. Positive/negative correlations were not relabelled as TREATS or CONTRAINDICATED_FOR.
The five canonical predicates still require independent clinical labels and precision acceptance.

## Fresh retrieval evaluation

24 development and 32 new holdout queries across seven previously unused source families, translations
kept in the same split. These are weak source-finding qrels, not clinical reasoning gold.
All methods use the same corpus and graph snapshot. Hybrid+rerank and GraphRAG share the cross-encoder
budget; adaptive routing intentionally avoids reranking Dense fallback. Comparisons therefore describe
end-to-end policies; they do not isolate a pure graph effect across every method.

{chr(10).join(table)}

External paid calls and generation calls: zero. Monetary hardware cost is unknown, not zero.
Faithfulness, Answer Correctness and Citation Accuracy remain unmeasured without authorized outputs
and reviewed answer labels. No GraphRAG default promotion follows from these weak qrels.

## Remaining acceptance

NER/linking/relation model quality gates remain unmet. Independent seven-type Vietnamese annotations,
clinical relation/multi-hop qrels and genuine source/assertion approvals remain missing. The ViMedNER
repository had no explicit dataset reuse licence, so its files were not treated as permitted training data.
Provider authorization and approved corpus are required for generation evaluation. These are distinct
from the remaining technical model quality work; neither group is marked completed.

Regression: {regression["counts"]["tests"]} passed, zero failures/errors/skips; Safety Gate 20/20; Ruff PASS.
Dermatology training remains suspended; ABSTAINED and safety/provider gates are unchanged.
"""
    Path("docs/knowledge-graph-development-v2.md").write_text(note, encoding="utf-8")
    print(json.dumps({"execution": str(path), "regression": regression["counts"]}), flush=True)


if __name__ == "__main__":
    main()
