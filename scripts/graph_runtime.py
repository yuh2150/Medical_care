"""Attach draft-only graph experiments to their exact corpus and terminology snapshots."""

import json
from pathlib import Path

from medical_ai.knowledge_graph.application.seeds import EntitySeedResolver
from medical_ai.knowledge_graph.application.terminology import DraftTerminologyIndex
from medical_ai.knowledge_graph.domain.models import Assertion, Concept, GraphSnapshot
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever
from scripts.knowledge_runtime import attach_runtime


def attach_graph(root=None):
    if root is None:
        state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
        root = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    root = Path(root)
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    runtime = attach_runtime(checkpoint_path=result["checkpoint_path"])
    snapshot = GraphSnapshot.model_validate_json((root / "snapshot.json").read_text(encoding="utf-8"))
    if snapshot.scope.lane != "draft_research":
        raise PermissionError("Research attachment cannot access a serving snapshot")
    concepts = [Concept.model_validate(row) for row in json.loads((root / "concepts.json").read_text(encoding="utf-8"))]
    assertions = [
        Assertion.model_validate(row) for row in json.loads((root / "assertions.json").read_text(encoding="utf-8"))
    ]
    repo = AssertionRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    repo.setup()
    store = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="draft_research"
    )
    aliases = {}
    for row in json.loads((root / "mentions-for-independent-review.json").read_text(encoding="utf-8")):
        aliases.setdefault(row["local_concept_id"], set()).add(row["prediction"]["surface"])
    terminology = None
    if result.get("draft_terminology_registry"):
        terminology = DraftTerminologyIndex(
            json.loads(Path(result["draft_terminology_registry"]).read_text(encoding="utf-8"))
        )
    resolver = EntitySeedResolver(
        concepts,
        terminology=terminology,
        mention_aliases=aliases,
        active_ids={
            concept.concept_id for assertion in assertions for concept in (assertion.subject, assertion.object)
        },
    )
    graph = GraphEvidenceRetriever(
        projection=store,
        assertions=repo,
        documents=runtime["repository"],
        scope=snapshot.scope,
        concepts=concepts,
        seed_resolver=resolver,
    )
    return {
        "root": root,
        "result": result,
        "runtime": runtime,
        "snapshot": snapshot,
        "assertions": assertions,
        "concepts": concepts,
        "graph": graph,
        "store": store,
        "repository": repo,
        "terminology": terminology,
    }
