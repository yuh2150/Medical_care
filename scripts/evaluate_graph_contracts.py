"""Actual draft graph retrieval/path contracts and paired extraction yield, not clinical gold evaluation."""

import asyncio
import json
import time
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from uuid import uuid4

from medical_ai.knowledge_graph.application.extraction import ExplicitRelationExtractor
from medical_ai.knowledge_graph.application.path_validation import PathCitationValidator
from medical_ai.knowledge_graph.application.relations import ContextRelationExtractor
from medical_ai.knowledge_graph.application.seeds import EntitySeedResolver
from medical_ai.knowledge_graph.application.terminology import DraftTerminologyIndex
from medical_ai.knowledge_graph.domain.models import Assertion, Concept, Evidence, GraphSnapshot, Mention
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever
from medical_ai.rag.application.ranking_metrics import ranking_metrics
from medical_ai.rag.domain.models import RetrievalFilters
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint

DB = "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"


def paired_extraction(documents):
    previous = Path("artifacts/evidence/knowledge_graph/runs/a888cb70e36c4b47a79538875fe674bc")
    mentions = json.loads((previous / "mentions-for-independent-review.json").read_text(encoding="utf-8"))
    concepts = {
        row["concept_id"]: Concept.model_validate(row)
        for row in json.loads((previous / "concepts.json").read_text(encoding="utf-8"))
    }
    grouped = defaultdict(list)
    for row in mentions:
        grouped[row["chunk_id"]].append(row)
    old, new = ExplicitRelationExtractor(), ContextRelationExtractor()
    counts = {"legacy": 0, "context_lists": 0}
    for chunk_id, rows in grouped.items():
        chunk = documents.get_chunks(chunk_ids=[chunk_id])[0]
        doc = documents.get_document(document_id=chunk.document_id)
        ev = Evidence(
            tenant_id=chunk.tenant_id,
            document_id=chunk.document_id,
            document_version=doc.governance.version,
            approval_revision=doc.governance.approval_revision,
            chunk_id=chunk_id,
            chunk_sha256=sha256(chunk.text.encode()).hexdigest(),
            start=chunk.start_offset,
            end=chunk.end_offset,
            quote=chunk.text,
            source_uri=chunk.metadata.get("publisher_url") or doc.raw_uri,
            license_id=chunk.metadata["license_id"],
            pipeline_version=chunk.metadata["pipeline_version"],
        )
        spans = [Mention.model_validate(row["prediction"]) for row in rows]
        linked = [concepts[row["local_concept_id"]] for row in rows]
        for name, extractor in (("legacy", old), ("context_lists", new)):
            counts[name] += len(extractor.extract(chunk.text, spans, linked, ev))
    return {
        "same_cached_model_mentions": len(mentions),
        "same_source_chunks_with_mentions": len(grouped),
        "same_corpus": "31-document frozen run",
        "candidate_yield": counts,
        "new_diagnostics": dict(new.diagnostics),
        "clinical_precision_or_f1": None,
        "reason": "Identical real source spans and predictions; candidate yield is not relation accuracy",
    }


async def observe(graph, cases):
    validator = PathCitationValidator(graph)
    filters = RetrievalFilters(tenant_id=graph.scope.tenant_id)
    results = []
    for case in cases:
        started = time.perf_counter()
        values = await graph.search(query=case["query"], filters=filters, limit=40)
        paths = [path for value in values for path in value.metadata.get("graph_support_paths", [])]
        observed = list(dict.fromkeys(hop["assertion_id"] for path in paths for hop in path))
        citations = {value.chunk_id for value in values}
        valid = [
            validator.validate(
                path,
                filters=filters,
                cited_chunk_ids=citations,
                claim_polarity=path[0]["polarity"],
                quoted_context=" ".join(hop["context"] for hop in path),
            )
            for path in paths
        ]
        results.append(
            {
                **case,
                **ranking_metrics(observed, set(case["expected_assertion_ids"]), k=5),
                "graph_hit": bool(values),
                "expected_path_covered": set(case["expected_assertion_ids"]).issubset(observed),
                "returned_paths": len(paths),
                "valid_paths": sum(valid),
                "latency_ms": (time.perf_counter() - started) * 1000,
                "generation_executed": False,
            }
        )
    return results


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    root = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    snapshot = GraphSnapshot.model_validate_json((root / "snapshot.json").read_text())
    assertions = [
        Assertion.model_validate(row) for row in json.loads((root / "assertions.json").read_text(encoding="utf-8"))
    ]
    concepts = [Concept.model_validate(row) for row in json.loads((root / "concepts.json").read_text(encoding="utf-8"))]
    terms = DraftTerminologyIndex(
        json.loads(Path(state["knowledge_graph"]["draft_terminology_registry"]).read_text(encoding="utf-8"))
    )
    documents, repository = PostgresDocumentRepository(DB), AssertionRepository(DB)
    store = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    active = {c.concept_id for a in assertions for c in (a.subject, a.object)}
    resolver = EntitySeedResolver(concepts, terminology=terms, active_ids=active)
    graph = GraphEvidenceRetriever(
        projection=store,
        assertions=repository,
        documents=documents,
        scope=snapshot.scope,
        concepts=concepts,
        seed_resolver=resolver,
    )
    parents = {key: key for key in active}

    def component(key):
        if parents[key] != key:
            parents[key] = component(parents[key])
        return parents[key]

    for a in assertions:
        parents[component(a.subject.concept_id)] = component(a.object.concept_id)
    groups = defaultdict(list)
    for key in sorted(active):
        groups[component(key)].append(key)
    group_ids = {key: sha256("|".join(keys).encode()).hexdigest() for key, keys in groups.items()}
    ordered_groups = sorted(group_ids.values())
    if len(ordered_groups) < 2:
        raise RuntimeError("Only one connected component; cannot claim disjoint graph development/holdout")
    holdout = set(ordered_groups[: max(1, len(ordered_groups) // 3)])
    cases = []
    for a in assertions:
        group = group_ids[component(a.subject.concept_id)]
        variants = [("preferred_source_label", a.subject.label)]
        term = terms.terms.get(a.subject.concept_id.removeprefix("MESH:"), {}) if a.subject.namespace == "MESH" else {}
        if term.get("vi_aliases"):
            variants.append(("vi_source_label", term["vi_aliases"][0]))
        for language, query in variants:
            cases.append(
                {
                    "query": query,
                    "kind": "single_hop_lookup",
                    "language": language,
                    "component": group,
                    "split": "holdout" if group in holdout else "development",
                    "expected_assertion_ids": [a.assertion_id],
                }
            )
        for b in assertions:
            if a.assertion_id >= b.assertion_id or a.polarity != b.polarity:
                continue
            shared = {a.subject.concept_id, a.object.concept_id} & {b.subject.concept_id, b.object.concept_id}
            if shared and a.subject.concept_id not in shared:
                cases.append(
                    {
                        "query": a.subject.label,
                        "kind": "two_hop_storage_path",
                        "language": "preferred_source_label",
                        "component": group,
                        "split": "holdout" if group in holdout else "development",
                        "expected_assertion_ids": [a.assertion_id, b.assertion_id],
                    }
                )
    # Keep all aliases and cases from a connected component in one split; no split search or quality tuning.
    grouped_cases = defaultdict(list)
    for case in cases:
        grouped_cases[case["component"]].append(case)
    quota = max(2, 250 // len(grouped_cases))
    cases = []
    for group in sorted(grouped_cases):
        for kind in ("single_hop_lookup", "two_hop_storage_path"):
            subset = [case for case in grouped_cases[group] if case["kind"] == kind]
            subset.sort(key=lambda case: sha256(json.dumps(case, sort_keys=True).encode()).hexdigest())
            cases.extend(subset[: max(1, quota // 2)])
    output = Path("artifacts/evidence/knowledge_graph/structural") / uuid4().hex
    output.mkdir(parents=True)
    spec = {
        "scope": "Observed unreviewed assertion-ID lookup/storage path benchmark, not medical relationship truth or clinical reasoning gold",
        "connected_components": len(groups),
        "cases": cases,
        "medical_relation_gold": None,
        "clinical_multi_hop_gold": None,
    }
    spec_path = output / "benchmark.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    rows = asyncio.run(observe(graph, cases))
    summaries = {}
    for split in ("development", "holdout"):
        subset = [row for row in rows if row["split"] == split]
        summaries[split] = {
            "queries": len(subset),
            "kinds": dict(Counter(row["kind"] for row in subset)),
            "graph_hit_rate": mean(row["graph_hit"] for row in subset) if subset else None,
            "mrr": mean(row["mrr"] for row in subset) if subset else None,
            "recall_at_5": mean(row["recall_at_k"] for row in subset) if subset else None,
            "expected_path_coverage": mean(row["expected_path_covered"] for row in subset) if subset else None,
            "valid_returned_path_fraction": sum(row["valid_paths"] for row in subset)
            / max(1, sum(row["returned_paths"] for row in subset)),
            "mean_latency_ms": mean(row["latency_ms"] for row in subset) if subset else None,
        }
    report = {
        "graph_scope": snapshot.scope.model_dump(mode="json"),
        "scope": spec["scope"],
        "structural_metrics": summaries,
        "paired_extraction": paired_extraction(documents),
        "rows": rows,
        "clinical_relation_f1": None,
        "clinical_reasoning_accuracy": None,
        "clinical_approvals": 0,
        "generation_calls": 0,
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for task in ("KG-006", "KG-011", "KG-014", "KG-015"):
        current = state["tasks"][task]
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(path), str(spec_path), *current["evidence"]],
            details={
                "technical_evaluation": summaries,
                "paired_extraction": report["paired_extraction"],
                "blocker_type": "EXPERT_REVIEW_AND_CLINICAL_EVALUATION",
            },
            blockers=[
                "Real source/graph structural benchmark and paired extraction executed. Source assertions remain unapproved; structural paths are not medical entailment or independent clinical relation/reasoning gold."
            ],
        )
    update_graph_checkpoint(structural_evaluation=str(path))
    print(json.dumps({"metrics": summaries, "paired_extraction": report["paired_extraction"]}), flush=True)
    store.close()


if __name__ == "__main__":
    main()
