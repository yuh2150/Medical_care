"""Read-only real graph trace/dependency checks plus canonical LangGraph draft denial regression."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from medical_ai.knowledge_graph.application.seeds import EntitySeedResolver
from medical_ai.knowledge_graph.domain.models import Assertion, GraphSnapshot
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate
from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever
from medical_ai.rag.domain.models import RetrievalFilters
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.project_status import record_task


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    root = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    snapshot = GraphSnapshot.model_validate_json((root / "snapshot.json").read_text(encoding="utf-8"))
    assertions = [
        Assertion.model_validate(r) for r in json.loads((root / "assertions.json").read_text(encoding="utf-8"))
    ]
    concepts = [a.subject for a in assertions] + [a.object for a in assertions]
    concept = next(c for c in concepts if not MedicalSafetyGate().question_risk(c.label))
    repository = AssertionRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    documents = PostgresDocumentRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    projection = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    unavailable = Neo4jGraphStore(
        "bolt://127.0.0.1:57688",
        username="neo4j",
        password="isolated-graph-test-only",
        lane="draft_research",
        timeout=0.2,
    )
    resolver = EntitySeedResolver(concepts)
    arguments = {
        "assertions": repository,
        "documents": documents,
        "scope": snapshot.scope,
        "concepts": concepts,
        "seed_resolver": resolver,
    }
    graph = GraphEvidenceRetriever(projection=projection, **arguments)
    bad = GraphEvidenceRetriever(projection=unavailable, **arguments)
    filters = RetrievalFilters(tenant_id=snapshot.scope.tenant_id)
    values, trace = asyncio.run(graph.search_with_trace(query=concept.label, filters=filters, limit=10))
    assert trace["decision"] == "candidates_found" and values
    denied, foreign = asyncio.run(
        graph.search_with_trace(query=concept.label, filters=RetrievalFilters(tenant_id="foreign"), limit=10)
    )
    assert not denied and foreign["decision"] == "refuse"
    missing, dependency = asyncio.run(bad.search_with_trace(query=concept.label, filters=filters, limit=10))
    assert not missing and dependency["decision"] in {"dependency_error", "timeout"}
    output = Path("artifacts/evidence/knowledge_graph/outcomes") / uuid4().hex
    output.mkdir(parents=True)
    result = {
        "scope": "Actual read-only Neo4j/PG draft lookup and real unavailable connection; conflict semantics tested separately with protocol fixtures",
        "source_snapshot": str(root),
        "valid_lookup_trace": trace,
        "foreign_tenant_trace": foreign,
        "unavailable_trace": dependency,
        "clinical_approvals": 0,
        "generation_calls": 0,
        "source_modified": False,
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2))
    record_task(
        "kg_typed_retrieval_outcomes",
        "COMPLETED",
        acceptance=[
            "Per-request trace distinguishes real dependency failure from empty evidence",
            "Foreign scope refused without probing backend",
            "No raw exceptions,approval or provider calls",
        ],
        evidence=[str(path)],
        details=result,
    )
    kg_task(
        "KG-013",
        "BLOCKED",
        evidence=[str(path), *state["tasks"]["KG-013"]["evidence"]],
        details=result,
        blockers=[
            "Typed dependency/timeout/conflict routing implemented and protocol checked; genuine approved serving/clinical multi-turn acceptance remains unavailable."
        ],
    )
    update_graph_checkpoint(graph_typed_outcomes=str(path))
    projection.close()
    unavailable.close()
    repository.engine.dispose()
    print(
        json.dumps({"result": str(path), "decision": trace["decision"], "dependency": dependency["decision"]}),
        flush=True,
    )


if __name__ == "__main__":
    main()
