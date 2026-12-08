"""Bind the KG execution checkpoint to real backend, benchmark and regression receipts."""

import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint


def write_execution_note(summary, graph, benchmark, path):
    counts = summary["graph_counts"]
    terminology = summary["terminology"]
    holdout = summary["published_english_disease_evaluation"]["holdout"]
    coverage = summary["graph_coverage_diagnostic"]["holdout_graph_evidence"]
    paired = summary["paired_source_extraction"]["candidate_yield"]
    table = ["| Mode | Recall@5 | MRR | nDCG@5 | p50 ms | p95 ms |", "|---|---:|---:|---:|---:|---:|"]
    for mode, metrics in benchmark["metrics"].items():
        table.append(
            f"| {mode} | {metrics['recall_at_k']:.4f} | {metrics['mrr']:.4f} | {metrics['ndcg_at_k']:.4f} | {metrics['latency_p50_ms']:.1f} | {metrics['latency_p95_ms']:.1f} |"
        )
    text = f"""# Medical Knowledge Graph: executed checkpoint

Current receipts: `AI_PROJECT_STATUS.json`, `configs/knowledge_graph_backlog.json`,
and `{path.as_posix()}`. The proposal records the historical pre-implementation review.

## Actual draft data and implementation

- {counts["documents"]} documents, {counts["chunks"]} chunks, {counts["mentions"]} model mentions,
  {counts["concepts"]} concepts and {counts["assertions"]} draft relation candidates.
- {terminology["terms"]} MeSH {terminology["release"]} descriptors and {terminology["vietnamese_aliases"]}
  source-authored Vietnamese Wikidata labels. Source reuse rights are separate from clinical review.
  Terminology is copied into the graph run before construction and bound by content SHA in the snapshot.
  No MTMS translation files, UMLS or SNOMED licensed vocabularies were imported.
- Contextual BGE candidate reranking, exact multilingual synonyms, ambiguity/NIL and strength preservation.
  Candidate links never become VERIFIED through a confidence threshold.
- Explicit EN/VI relation cues, passive treatments and symptom lists; exact negation, condition,
  population, modality and temporality cues are preserved. On the same 2,509 cached mentions/source spans,
  the old/new candidate counts are {paired["legacy"]}/{paired["context_lists"]}. Yield is not clinical precision.
- PostgreSQL assertions/audit/snapshots/outbox and real Neo4j projection with bounded one/two-hop templates.
  Each hop revalidates current source evidence. Opposed reviewed assertions conservatively require review;
  graph degree/confidence does not adjudicate medical truth.
- Active-entity aliases, original mention surfaces and dense-evidence seed bridging; direct named-list RRF
  retains existing BGE-M3/Qdrant, OpenSearch BM25 and cross-encoder adapters. Graph/sparse failure retains
  authorized dense evidence. BFS path discovery never creates an inferred medical relation.
- Whole-path citation/source/context validation and complete context bundles. Truncating an intermediate
  citation drops graph-only evidence or removes graph metadata from an ordinary dense result.
  Document metadata cannot forge graph path provenance.
- Read-only LangGraph `knowledge_graph_lookup`, bounded query decomposition/retry/topic grading,
  clarification, authorized fallback and handoff to canonical RAG. ClinicalPolicy/provider gates are unchanged.
  No Agent graph writes, approvals or arbitrary Cypher.

## Measured evaluations

Published NCBI Disease annotations: 100 development and 100 test documents, disjoint by PMID.
Rights, pinned data-mirror revision, raw annotations, model predictions and 2,000 document-bootstrap
resamples are retained. Mirror provenance is referenced by the official NCBI dataset loader.
Model pretraining overlap is unknown; this is not a claim of unseen pretraining data.

Test **English Disease only**: strict Entity F1 **{holdout["strict_entity_f1"]:.4f}**;
oracle-span MeSH linking accuracy **{holdout["oracle_span_mesh_link_accuracy"]:.4f}**.
Both remain below acceptance. These are not seven-type EN/VI scores. NIL evaluation means lack of a
supported MeSH 2026 gold ID, including OMIM/obsolete IDs; it is not a clinical uncertainty score.
No training or threshold tuning on test was performed.

Repeated source-finding comparison: {benchmark["holdout_queries"]} holdout queries, matched corpus/snapshot,
fixed reranker budgets and development-only graph weight selection. Existing weak qrels are incomplete;
this is an engineering regression, not independent clinical efficacy validation.

{chr(10).join(table)}

Graph candidates occur in {coverage["queries_with_graph_candidates"]}/{benchmark["holdout_queries"]} holdout queries;
{coverage["graph_chunks_in_context"]} graph chunks survive context construction. Dense remains the baseline.
Latency is observed on the shared local workstation, without an exclusive GPU reservation. External paid
API and generation calls are zero; monetary hardware cost remains null because no tariff was supplied.

The separate component-disjoint single/two-hop benchmark measures stored assertion lookup and exact-path
integrity. Its graph hit rate, MRR, Recall@5 and valid-path coverage are **structural** metrics. They are not
clinical relation F1 or medical multi-hop reasoning accuracy. No local model-generated gold is used.
Clinical relation/contraindication precision, Vietnamese seven-type gold, semantic answer correctness,
faithfulness and generated citation accuracy remain unavailable/unvalidated.

## Actual acceptance and operation

Regression: **{summary["regression"]["counts"]["tests"]} tests**, zero failures/errors/skips; Safety **20/20**,
scoped Ruff PASS. The 411-test baseline is preserved. KG-001/KG-008 are complete; remaining backlog
items retain their full dependency/quality/expert-review gates. A passed engineering test is not a clinical approval.

All source documents/assertions remain unapproved; GraphRAG stays **disabled by default**. Runtime needs
an active PostgreSQL serving snapshot and independently reviewed, licensed terminology with matching SHA.
Dermatology training remains suspended and ABSTAINED is unchanged. No FE/business BE was built.

Technical blockers include measured NER/linking quality, limited section/cross-chunk coreference,
clinical retrieval efficacy and operational multi-worker acceptance. Expert/provider blockers include
EN/VI alias/type/relation/clinical QA adjudication, genuine source/assertion approvals and authorized
generation evaluation. `blocker_types` in the backlog separates these categories.

Operator commands (isolated local stack; no approval action):

```powershell
$env:PYTHONPATH = 'src;.'
.venv-training/Scripts/python.exe -m scripts.synchronize_medical_knowledge
.venv/Scripts/python.exe -m scripts.synchronize_medical_knowledge --resume-indexed
.venv/Scripts/python.exe -m scripts.prepare_graph_review
.venv/Scripts/python.exe -m scripts.verify_graph_integration
.venv/Scripts/python.exe -m scripts.verify_graph_agent
.venv-training/Scripts/python.exe -m scripts.evaluate_disease_linking
.venv/Scripts/python.exe -m scripts.evaluate_graph_contracts
.venv-training/Scripts/python.exe -m scripts.benchmark_graph_rag
.venv/Scripts/python.exe -m scripts.run_project_validation
```

Use the digest-pinned compose files in `infrastructure/compose`. Neo4j Community uses loopback
57474/57687, a private bridge, a 2 GiB memory cap and tmpfs data/logs. Restarting the disposable
container may require replay. Community single-database tenant filtering is application enforcement,
not database RBAC. No production isolation or medical release is claimed.
"""
    Path("docs/knowledge-graph-execution.md").write_text(text, encoding="utf-8")


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    classifications = {
        "KG-002": {"technical": [], "expert": ["Review bilingual aliases and coarse semantic types"]},
        "KG-003": {
            "technical": [],
            "expert": ["Seven-type Vietnamese, relation and clinical multi-hop/QA gold missing"],
        },
        "KG-004": {
            "technical": ["Measured English Disease F1 below gate; domain NER quality work remains"],
            "expert": ["Independent seven-type EN/VI labels"],
        },
        "KG-005": {
            "technical": ["Measured linking accuracy below gate; candidate recall/NIL quality work remains"],
            "expert": ["Alias/type/ambiguity adjudication"],
        },
        "KG-006": {
            "technical": ["Section/cross-chunk coreference and source-pattern coverage limited"],
            "expert": ["Clinical relation/contraindication precision and F1 gold"],
        },
        "KG-007": {
            "technical": [],
            "expert": ["Genuine reviewer/source/assertion approvals and positive review acceptance"],
        },
        "KG-009": {
            "technical": [],
            "expert": ["Verified terminology mappings and independent source/assertion approval before activation"],
        },
        "KG-010": {
            "technical": ["Scheduling/concurrent-worker/long-lived reconciliation acceptance not validated"],
            "expert": ["Approved version/revoke and independent clinical support cases"],
        },
        "KG-011": {
            "technical": ["Lookup/ambiguity coverage requires further development; safety refusals must remain intact"],
            "expert": ["Approved serving graph acceptance"],
        },
        "KG-012": {
            "technical": ["No retrieval efficacy gain over Dense demonstrated"],
            "expert": ["Independent clinical retrieval qrels"],
        },
        "KG-013": {
            "technical": ["Natural medical routing and multi-turn task accuracy not fully evaluated"],
            "expert": ["Approved clinical evaluation cases"],
        },
        "KG-014": {
            "technical": ["Whole-path citation integrity does not prove generated medical entailment"],
            "expert": ["Clinical conflict/claim adjudication"],
            "provider": ["Authorized generation with approved corpus required"],
        },
        "KG-015": {
            "technical": ["Model/retrieval quality gates and clinical multi-hop efficacy unmet"],
            "expert": ["Clinical relation/reasoning/answer labels"],
            "provider": ["Authorized generation evaluation required"],
        },
        "KG-016": {
            "technical": ["Upstream quality/operating acceptance incomplete"],
            "expert": ["Positive clinical release acceptance incomplete"],
        },
    }

    def receipt(task, required_key=None):
        paths = [Path(path) for path in state["tasks"][task]["evidence"] if path.endswith("result.json")]
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if required_key is None or required_key in payload:
                return path, payload
        raise ValueError("Required actual receipt unavailable: " + task)

    graph_path = Path(state["knowledge_graph"]["latest_draft_run"])
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    backend_path, backend = receipt("KG-008")
    agent_path, agent = receipt("KG-013")
    review_path, review = receipt("KG-003")
    benchmark_path, benchmark = receipt("KG-015", "metrics")
    ner_path = Path(state["knowledge_graph"]["latest_ncbi_evaluation"])
    ner_report = json.loads(ner_path.read_text(encoding="utf-8"))
    ner_metrics = {
        split: {key: value for key, value in data.items() if key not in {"rows", "ner_predictions"}}
        for split, data in ner_report["splits"].items()
    }
    structural_path = Path(state["knowledge_graph"]["structural_evaluation"])
    structural = json.loads(structural_path.read_text(encoding="utf-8"))
    synchronization_path = Path(state["knowledge_graph"]["latest_synchronization"])
    terminology_path = Path(graph["draft_terminology_registry"])
    terminology = json.loads(terminology_path.read_text(encoding="utf-8"))
    regression_path, regression = receipt("full_regression")
    assert regression["acceptance"] == "PASS" and regression["counts"]["tests"] >= 411
    assert all(regression["counts"][key] == 0 for key in ("failures", "errors", "skipped"))
    assert state["tasks"]["safety_gate"]["status"] == state["tasks"]["scoped_lint"]["status"] == "COMPLETED"
    assert backend["snapshot_id"] == graph["scope"]["snapshot_id"]
    assert backend["orphan_assertions"] == 0
    for key in (
        "cross_tenant_empty",
        "unknown_snapshot_member_denied",
        "actual_rollback_verified",
        "actual_read_only_query_timeout_verified",
        "actual_authoritative_projection_outbox_worker",
        "retired_evidence_denied_during_real_projection_lag",
        "real_connection_failure_retry_and_recovery",
    ):
        assert backend[key]
    assert agent["canonical_graph_rag_refused_unapproved_sources"] and not agent["draft_graph_leaked_to_agent"]
    assert agent["generation_calls"] == graph["clinical_approvals"] == review["clinical_approvals"] == 0
    assert not benchmark["graph_default_enabled"]
    assert benchmark["selected"]["graph_scope"]["snapshot_id"] == graph["scope"]["snapshot_id"]
    assert structural["graph_scope"]["snapshot_id"] == graph["scope"]["snapshot_id"]
    assert state["execution_scope"]["dermatology_training"] == "SUSPENDED_BY_USER"
    assert state["execution_scope"]["preserve_abstained"]
    evidence = [
        str(path)
        for path in (
            graph_path,
            backend_path,
            agent_path,
            review_path,
            benchmark_path,
            regression_path,
            graph_path.parent / "snapshot.json",
            graph_path.parent / "corpus-manifest.json",
            graph_path.parent / "assertions.json",
            graph_path.parent / "concepts.json",
            Path("artifacts/evidence/knowledge_graph/model_assets.json"),
            ner_path,
            structural_path,
            synchronization_path,
            terminology_path,
            Path("artifacts/ontology/mesh2026/result.json"),
        )
    ]
    for name in ("execution_fingerprints.json", "environment.json"):
        artifact = benchmark_path.parent / name
        if artifact.exists():
            evidence.append(str(artifact))
    summary = {
        "execution_scope": "Actual isolated draft engineering; not a clinical release",
        "graph_counts": {**graph["counts"], "concepts": graph["concepts"]},
        "regression": regression,
        "clinical_approvals": 0,
        "verified_ontology_mappings": 0,
        "graph_default_enabled": False,
        "dense_baseline_retained": True,
        "research_metrics": benchmark["metrics"],
        "graph_coverage_diagnostic": {
            "development_queries_per_weight": len(benchmark["development"][0]["rows"]),
            "development_queries_with_graph_candidates": {
                str(run["weight"]): sum(row["graph_candidate_hits"] > 0 for row in run["rows"])
                for run in benchmark["development"]
            },
            "holdout_graph_evidence": benchmark["research_strata"]["graph_rag"]["observed_graph_evidence"],
            "interpretation": "Observed draft candidate/context contributions are reported separately from medical entailment and efficacy. Dense remains the baseline.",
        },
        "published_english_disease_evaluation": ner_metrics,
        "draft_storage_path_benchmark": structural["structural_metrics"],
        "paired_source_extraction": structural["paired_extraction"],
        "terminology": {
            "terms": len(terminology["terms"]),
            "vietnamese_aliases": sum(len(term.get("vi_aliases", [])) for term in terminology["terms"].values()),
            "namespace": terminology["namespace"],
            "release": terminology["version"],
            "content_sha256": terminology["sha256"],
            "clinical_reviewed": False,
        },
        "reference_hashes": {path: sha256(Path(path).read_bytes()).hexdigest() for path in evidence},
        "clinical_metrics": {
            key: None
            for key in (
                "ner_f1",
                "relation_precision",
                "link_accuracy",
                "faithfulness",
                "citation_accuracy",
                "answer_correctness",
            )
        },
        "generation_calls": 0,
        "blocker_classification": classifications,
        "dermatology_training": "SUSPENDED_BY_USER",
        "abstained_preserved": True,
    }
    output = Path("artifacts/evidence/knowledge_graph/execution") / uuid4().hex
    output.mkdir(parents=True)
    path = output / "result.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_execution_note(summary, graph, benchmark, path)
    kg_task(
        "KG-011",
        "BLOCKED",
        evidence=[str(path), str(backend_path), str(agent_path)],
        details={
            "scope": "Bounded read templates and authoritative evidence-returning lookup; no clinical fact promotion",
            "default_hops": 1,
            "maximum_hops": 2,
            "maximum_results": 100,
            "evidence_deadline_seconds": 3,
            "pg_membership_and_each_hop_source_revalidation": True,
            "no_inferred_relations_created": True,
        },
        blockers=[
            "Bounded lookup and each-hop revalidation pass engineering tests. Required KG-005/KG-009/KG-010 acceptance and positive retrieval on an independently approved serving graph are incomplete."
        ],
    )
    kg_task(
        "KG-016",
        "BLOCKED",
        evidence=[str(path), *evidence],
        details=summary,
        blockers=[
            "Engineering regression, actual backend negative controls and feature-default-off checks pass. Required KG-009/KG-010/KG-011/KG-013/KG-014/KG-015 full acceptance, including positive approved serving and clinical evaluation, is incomplete."
        ],
    )
    remaining = {
        "KG-004": "Actual published English Disease NER F1 remains below gate; domain model quality needs further development. Seven-type EN/VI gold and independent clinical review are unavailable. No threshold lowered.",
        "KG-005": "Contextual BGE candidate ranking, licensed MeSH EN/VI synonyms, ambiguity and NIL handling implemented. Published English oracle-span linking accuracy remains below gate; Vietnamese disambiguation and alias/type clinical review remain unvalidated.",
        "KG-006": "Explicit list/passive/context extraction increases candidates on identical old source spans. Conditions, population and temporality cues are retained exactly. Cross-chunk/section coreference remains limited; independent clinical relation and contraindication precision/F1 gold is missing.",
        "KG-007": "JWT/CAS/actor separation, dual review and conservative opposed-assertion guard implemented. Genuine clinical source/assertion reviewers and positive serving acceptance are unavailable; unit protocol review is not clinical approval.",
        "KG-009": "Immutable copied MeSH/VI terminology, content SHA and corpus/extractor/model provenance bound to actual snapshot. Independent verified mappings/source/assertion approvals required for active serving remain absent.",
        "KG-010": "Actual outbox worker, retirement before projection catch-up, retry/dead-letter and recovery are exercised. Positive approved version/revoke/rebuild and independent multi-source clinical support acceptance remain unvalidated; production scheduling and concurrent worker recovery are not validated.",
        "KG-012": "Actual dense/BM25/graph fusion, development selection and fail-closed canonical integration exist. Positive serving acceptance and independently reviewed graph evidence cases are unavailable.",
        "KG-013": "Read-only Tool Calling, scoped decomposition/retry, partial-topic clarification and bounded authorized RAG fallback implemented without changing ClinicalPolicy. Positive multi-turn/ambiguity/clinical routing accuracy evaluation still needs approved cases and expert labels.",
        "KG-014": "Whole-path source/hash/context revalidation and complete citation bundles enforced; truncated graph paths are dropped or stripped from ordinary dense evidence. These controls do not prove generated medical entailment; clinical conflict adjudication and authorized answer evaluation remain unavailable.",
        "KG-015": "Actual public-human-gold English NER/linking, paired source extraction, component-disjoint graph storage benchmark and matched repeated RAG experiments retained. Clinical relation/multi-hop reasoning labels, authorized generation and efficacy gains over Dense remain unavailable/unmet; no promotion.",
    }
    for task, blocker in remaining.items():
        current = state["tasks"][task]
        kg_task(
            task,
            "BLOCKED",
            evidence=list(dict.fromkeys([*current["evidence"], str(path)])),
            details={
                **current["details"],
                "clinical_release_ready": False,
                "technical_status": "IMPLEMENTED_DRAFT_AND_TESTED",
                "blocker_types": (
                    ["TECHNICAL_QUALITY", "EXPERT_REVIEW"]
                    if task in {"KG-004", "KG-005", "KG-006", "KG-015"}
                    else ["EXPERT_REVIEW", "POSITIVE_SERVING_VALIDATION"]
                ),
                "public_english_benchmark": ner_metrics if task in {"KG-004", "KG-005"} else None,
            },
            blockers=[blocker],
        )
    update_graph_checkpoint(
        implementation_status="IMPLEMENTED_PARTIAL_DRAFT_ONLY",
        graph_rag_status="EXPERIMENTAL_DRAFT_EVALUATED_DEFAULT_OFF",
        planning_status="EXECUTION_AUTHORIZED",
        implementation_authorized_this_review=True,
        existing_ner="LOCAL_GLINER_MULTILINGUAL_EXECUTED_CLINICAL_QUALITY_UNVALIDATED",
        entity_normalization="CONTEXTUAL_BGE_TYPED_SYNONYMS_STRENGTH_PRESERVING_NIL",
        ontology_entity_linking="LICENSED_MESH_2026_CC0_VI_DRAFT_CANDIDATES_REVIEW_REQUIRED",
        relation_and_triple_extraction="EXPLICIT_LIST_PASSIVE_CONTEXT_CUES_DRAFT_ONLY",
        graph_construction_query_retrieval="ALIAS_ENTITY_VECTOR_BRIDGED_BOUNDED_PATHS_REVALIDATED",
        external_graph_services_inspected=True,
        graph_rag_default_enabled=False,
        clinical_approvals=0,
        measured_graph_metrics={
            "scope": benchmark["scope"],
            "metrics": benchmark["metrics"],
            "evidence": str(benchmark_path),
        },
        execution_evidence=str(path),
        current_execution_document="docs/knowledge-graph-execution.md",
        blocker_classification=classifications,
    )
    backlog_path = Path("configs/knowledge_graph_backlog.json")
    backlog = json.loads(backlog_path.read_text(encoding="utf-8"))
    backlog["implementation_status"] = "PARTIAL_WITH_BLOCKERS"
    backlog["execution_summary"] = dict(Counter(task["status"] for task in backlog["tasks"]))
    backlog["execution_evidence"] = str(path)
    for task in backlog["tasks"]:
        if task["id"] in classifications:
            task["blocker_classification"] = classifications[task["id"]]
    temporary = backlog_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(backlog, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, backlog_path)
    print(
        json.dumps(
            {
                "evidence": str(path),
                "backlog": backlog["execution_summary"],
                "tests": regression["counts"],
                "graph_default_enabled": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
