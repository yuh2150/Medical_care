"""Build a real, isolated, unapproved graph from the existing frozen corpus."""

import argparse
import json
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import torch

from medical_ai.knowledge_graph.application.construction import GraphBuilder
from medical_ai.knowledge_graph.application.extraction import (
    EntityNormalizer,
    GlinerMedicalNer,
)
from medical_ai.knowledge_graph.application.relations import ContextRelationExtractor
from medical_ai.knowledge_graph.application.terminology import ContextualEntityLinker, DraftTerminologyIndex
from medical_ai.knowledge_graph.domain.models import Assertion, GraphScope, GraphSnapshot
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.knowledge_runtime import attach_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-checkpoint")
    parser.add_argument("--corpus-manifest")
    parser.add_argument("--terminology")
    parser.add_argument("--biomedical-ner-report", help="Opt-in local development-selected disease-family checkpoint")
    parser.add_argument("--semantic-linker-report", help="Opt-in development-calibrated draft linking policy")
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path("artifacts/evidence/knowledge_graph/runs") / uuid4().hex
    root.mkdir(parents=True)
    if args.terminology:
        pinned_terms = root / "draft-terminology-registry.json"
        pinned_terms.write_bytes(Path(args.terminology).read_bytes())
        args.terminology = str(pinned_terms)
    runtime = attach_runtime(checkpoint_path=args.corpus_checkpoint)
    checkpoint = runtime["checkpoint"]
    models = json.loads(Path("artifacts/evidence/knowledge_graph/model_assets.json").read_text())
    for asset in models["files"]:
        if sha256(Path(asset["path"]).read_bytes()).hexdigest() != asset["sha256"]:
            raise ValueError("NER model assets changed")
    scope = GraphScope(
        tenant_id=checkpoint["tenant"], snapshot_id=root.name, lane="draft_research", max_hops=2, limit=100
    )
    repository = AssertionRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    repository.setup()
    projection = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    projection.setup()
    started = time.perf_counter()
    ner = GlinerMedicalNer(
        "artifacts/models/gliner-multi-v2.1",
        revision=models["revision"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    model_fingerprints = {}
    if args.biomedical_ner_report:
        from medical_ai.knowledge_graph.infrastructure.biomedical_ner import BiomedicalNerEnsemble, BiomedicalTokenNer

        report_path = Path(args.biomedical_ner_report)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for name, expected in report["checkpoint_files"].items():
            if sha256((Path(report["checkpoint"]) / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Biomedical checkpoint differs from development selection")
        revision = sha256(report_path.read_bytes()).hexdigest()
        ner = BiomedicalNerEnsemble(
            ner,
            BiomedicalTokenNer(
                report["checkpoint"], revision=revision, device="cuda" if torch.cuda.is_available() else "cpu"
            ),
        )
        model_fingerprints[str(report_path)] = revision
    normalizer = (
        ContextualEntityLinker(
            DraftTerminologyIndex(
                json.loads(Path(args.terminology).read_text(encoding="utf-8")), embeddings=runtime["embeddings"]
            )
        )
        if args.terminology
        else EntityNormalizer()
    )
    if args.semantic_linker_report:
        from medical_ai.knowledge_graph.application.semantic_linking import load_semantic_linker

        if not args.terminology:
            raise ValueError("Semantic linking requires the pinned source terminology snapshot")
        normalizer = load_semantic_linker(args.semantic_linker_report, runtime["embeddings"])
        pinned_payload = json.loads(Path(args.terminology).read_text(encoding="utf-8"))
        if pinned_payload["sha256"] != normalizer.terminology.payload["sha256"]:
            raise ValueError("Graph terminology differs from linking policy")
        model_fingerprints[args.semantic_linker_report] = sha256(
            Path(args.semantic_linker_report).read_bytes()
        ).hexdigest()
    builder = GraphBuilder(
        ner=ner,
        normalizer=normalizer,
        relations=ContextRelationExtractor(),
        repository=repository,
        projection=projection,
        documents=runtime["repository"],
    )
    mention_rows = []
    counts, concepts, assertions = builder.build(
        scope=scope,
        document_ids=[r["document_id"] for r in checkpoint["documents"]],
        progress=lambda counts: print("Graph extraction " + json.dumps(counts), flush=True),
        mention_sink=mention_rows.append,
    )
    elapsed = time.perf_counter() - started
    replay = projection.project(scope=scope, assertions=assertions)
    assert all(a.review_status in {"draft", "pending_review", "rejected"} for a in assertions)
    assert repository.list(scope.model_copy(update={"lane": "serving"})) == []
    assert (
        projection.lookup(
            scope=scope.model_copy(update={"tenant_id": "another-tenant"}),
            concept_ids=[c.concept_id for c in concepts[:10]],
        )
        == []
    )
    try:
        projection.lookup(scope=scope.model_copy(update={"lane": "serving"}), concept_ids=[])
    except PermissionError:
        pass
    else:
        raise AssertionError("Draft graph deployment leaked into serving")
    manifest_bytes = Path(args.corpus_manifest or "artifacts/knowledge/v2/manifest.json").read_bytes()
    if sha256(manifest_bytes).hexdigest() != checkpoint["corpus_manifest_sha256"]:
        raise ValueError("Frozen corpus manifest does not match indexed checkpoint")
    snapshot = GraphSnapshot(
        scope=scope,
        corpus_manifest_sha256=sha256(manifest_bytes).hexdigest(),
        extractor_revision=builder.ner.revision + "+" + builder.relations.revision,
        ontology_versions={c.namespace: c.ontology_version for c in concepts},
        ontology_content_sha256={
            builder.normalizer.terminology.payload["namespace"]: builder.normalizer.terminology.payload["sha256"]
        }
        if args.terminology
        else {},
        status="ready",
    )
    repository.save_snapshot(snapshot, [a.assertion_id for a in assertions])
    for name, value in [
        ("concepts.json", [c.model_dump(mode="json") for c in concepts]),
        ("assertions.json", [a.model_dump(mode="json") for a in assertions]),
        ("snapshot.json", snapshot.model_dump(mode="json")),
        ("mentions-for-independent-review.json", mention_rows),
    ]:
        (root / name).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "corpus-manifest.json").write_bytes(manifest_bytes)
    schema_path = Path("configs/knowledge_graph/schema.json")
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(
        json.dumps(
            {"assertion": Assertion.model_json_schema(), "snapshot": GraphSnapshot.model_json_schema()}, indent=2
        ),
        encoding="utf-8",
    )
    result = {
        "scope": scope.model_dump(mode="json"),
        "counts": counts,
        "concepts": len(concepts),
        "entity_type_counts": dict(Counter(c.entity_type for c in concepts)),
        "predicate_counts": dict(Counter(a.predicate for a in assertions)),
        "polarity_counts": dict(Counter(a.polarity for a in assertions)),
        "elapsed_seconds": elapsed,
        "projection_replay_assertions": replay,
        "clinical_approvals": 0,
        "ontology_links_verified": 0,
        "cross_tenant_isolation": True,
        "serving_lane_denied": True,
        "ner_quality_metrics": None,
        "relation_quality_metrics": None,
        "reason": "No independently reviewed clinical gold labels",
        "draft_ontology_candidates": sum(c.linking_status == "CANDIDATE" for c in concepts),
        "linking_decisions": dict(getattr(builder.normalizer, "decisions", {})),
        "relation_diagnostics": dict(builder.relations.diagnostics),
        "draft_terminology_registry": args.terminology,
        "checkpoint_path": str(runtime["checkpoint_path"]),
        "model_manifest": "artifacts/evidence/knowledge_graph/model_assets.json",
        "development_model_fingerprints": model_fingerprints,
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
    }
    path = root / "result.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    evidence = [
        str(path),
        str(root / "snapshot.json"),
        str(root / "assertions.json"),
        str(root / "concepts.json"),
        str(root / "mentions-for-independent-review.json"),
    ]
    for task in ["KG-004", "KG-005", "KG-006", "KG-009"]:
        kg_task(
            task,
            "BLOCKED",
            evidence=[
                *evidence,
                *json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))["tasks"][task]["evidence"],
            ],
            details=result,
            blockers=[
                "Actual draft execution implemented; independent EN/VI gold labels, reviewed ontology aliases and clinical approvals missing; full acceptance not claimed"
            ],
        )
    update_graph_checkpoint(
        implementation_status="IMPLEMENTED_PARTIAL_DRAFT_ONLY",
        runtime_wiring_found=True,
        implementation_authorized_this_review=True,
        graph_database_configured_in_repository=True,
        latest_draft_run=str(path),
        clinical_approvals=0,
        graph_rag_default_enabled=False,
    )
    print(json.dumps(result), flush=True)
    projection.close()


if __name__ == "__main__":
    main()
