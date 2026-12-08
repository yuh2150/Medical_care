"""Serving graph is opt-in and can never use a draft research snapshot."""

import json
from pathlib import Path

from medical_ai.knowledge_graph.application.extraction import OntologyRegistry
from medical_ai.knowledge_graph.domain.models import Concept, GraphSnapshot
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever


def build_serving_graph(settings, documents):
    if not settings.kg_snapshot_manifest or not settings.kg_password:
        raise ValueError("GraphRAG needs an active approved snapshot and configured credentials")
    path = Path(settings.kg_snapshot_manifest)
    snapshot = GraphSnapshot.model_validate_json(path.read_text(encoding="utf-8"))
    if snapshot.scope.lane != "serving" or snapshot.status != "active":
        raise PermissionError("Draft/research graph cannot be wired into serving")
    concepts = [
        Concept.model_validate(row) for row in json.loads(path.with_name("concepts.json").read_text(encoding="utf-8"))
    ]
    registry_data = json.loads(Path(settings.kg_ontology_registry).read_text(encoding="utf-8"))
    registry = OntologyRegistry(registry_data["entries"])
    if (
        not registry_data["serving_ontology_enabled"]
        or not concepts
        or any(
            not registry.validates(concept)
            or snapshot.ontology_versions.get(concept.namespace) != concept.ontology_version
            or snapshot.ontology_content_sha256.get(concept.namespace)
            != registry.entries.get(concept.namespace, {}).get("sha256")
            for concept in concepts
        )
    ):
        raise PermissionError("Serving requires independently verified terminology mappings")
    assertions = AssertionRepository(settings.database_url)
    if not assertions.snapshot_active(snapshot.scope, snapshot.activation_revision):
        raise PermissionError("Serving snapshot is not currently active in authoritative PostgreSQL")
    store = Neo4jGraphStore(settings.kg_uri, username=settings.kg_username, password=settings.kg_password)
    return GraphEvidenceRetriever(
        projection=store,
        assertions=assertions,
        documents=documents,
        scope=snapshot.scope,
        concepts=concepts,
    )
