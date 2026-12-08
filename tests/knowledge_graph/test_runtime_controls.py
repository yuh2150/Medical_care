"""Nonclinical engineering controls; no approved real medical relation is fabricated."""

from types import SimpleNamespace

import pytest

from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.graph.nodes import classify_intent
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.tools.knowledge_graph_tool import KnowledgeGraphTool
from medical_ai.knowledge_graph.application.extraction import EntityNormalizer, GlinerMedicalNer, OntologyRegistry
from medical_ai.knowledge_graph.domain.models import Assertion, EntityType, GraphScope, GraphSnapshot, Mention
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.knowledge_graph.infrastructure.runtime import build_serving_graph
from tests.knowledge_graph.test_invariants import assertion


def test_ner_windows_cover_tail_and_offsets_without_silent_truncation():
    class Ner:
        def predict_entities(self, text, labels, **kwargs):
            assert len(text) <= 320
            start = text.find("archive-tail")
            return (
                []
                if start < 0
                else [{"text": "archive-tail", "label": "anatomy", "start": start, "end": start + 12, "score": 0.8}]
            )

    text = "Archive record. " * 150 + "archive-tail"
    model = GlinerMedicalNer("unit-double", revision="unit")
    model._model = Ner()
    values = model.extract(text)
    assert len(values) == 1 and text[values[0].start : values[0].end] == "archive-tail"


def test_draft_graph_never_becomes_a_serving_tool_or_bootstrap(tmp_path):
    scope = GraphScope(tenant_id="unit", snapshot_id="unit", lane="draft_research")
    with pytest.raises(PermissionError):
        KnowledgeGraphTool(SimpleNamespace(scope=scope))
    path = tmp_path / "snapshot.json"
    snapshot = GraphSnapshot(
        scope=scope, corpus_manifest_sha256="a" * 64, extractor_revision="unit", ontology_versions={}
    )
    path.write_text(snapshot.model_dump_json())
    with pytest.raises(PermissionError):
        build_serving_graph(SimpleNamespace(kg_snapshot_manifest=str(path), kg_password="unit"), None)


@pytest.mark.parametrize(
    "message", ["knowledge graph asthma", "graph lookup hypertension", "đồ thị tri thức về hen phế quản"]
)
def test_explicit_graph_intent_does_not_get_shadowed_by_generic_knowledge_rag(message):
    result = classify_intent(AgentState(request=AgentRequest(message=message)))
    assert result["intents"] == ["knowledge_graph"]


def test_snapshot_membership_is_immutable_and_scoped_in_sql_fallback():
    repo = AssertionRepository("sqlite://")
    repo.setup()
    a = assertion()
    repo.put(a)
    scope = GraphScope(tenant_id="unit", snapshot_id="test", lane="draft_research", max_hops=2)
    snapshot = GraphSnapshot(
        scope=scope, corpus_manifest_sha256="a" * 64, extractor_revision="unit", ontology_versions={}
    )
    assert repo.save_snapshot(snapshot, [a.assertion_id])
    assert not repo.save_snapshot(snapshot, [a.assertion_id])
    assert repo.lookup(scope=scope, concept_ids=[a.subject.concept_id]) == [a.assertion_id]
    assert (
        repo.lookup(scope=scope.model_copy(update={"tenant_id": "foreign"}), concept_ids=[a.subject.concept_id]) == []
    )
    with pytest.raises(ValueError):
        repo.save_snapshot(snapshot, [])


def test_contraindication_dual_review_enforces_two_distinct_non_submitter_actors():
    # Only an in-memory nonclinical protocol record; no clinical source is approved here.
    a = assertion()
    a = Assertion.model_validate(
        {
            **a.model_dump(),
            "predicate": "CONTRAINDICATED_FOR",
            "subject": a.subject.model_copy(update={"entity_type": EntityType.DRUG}),
        }
    )
    repo = AssertionRepository("sqlite://")
    repo.setup()
    repo.put(a)

    def transition(action, actor, revision):
        return repo.transition(
            tenant_id="unit",
            assertion_id=a.assertion_id,
            expected_revision=revision,
            action=action,
            actor_id=actor,
            roles={"knowledge_manager", "clinical_reviewer"},
            evidence_valid=lambda _: True,
        )

    transition("submit", "submitter", 0)
    first = transition("approve", "reviewer-a", 1)
    assert first.review_status == "pending_review"
    with pytest.raises(PermissionError):
        transition("approve", "reviewer-a", 2)
    second = transition("approve", "reviewer-b", 2)
    assert second.review_status == "approved" and second.review_revision == 3


def test_reviewed_terminology_linking_requires_matching_release_and_content_hash():
    import json
    from hashlib import sha256

    terms = {"archive-code": {"label": "Archive alpha", "entity_type": "Disease", "aliases": ["archive alpha"]}}
    entry = {
        "namespace": "UNIT",
        "version": "unit-v1",
        "rights_verified": True,
        "aliases_reviewed": True,
        "license_id": "UNIT_PROTOCOL",
        "terms": terms,
        "sha256": sha256(json.dumps(terms, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
    }
    mention = Mention(
        surface="archive alpha", start=0, end=13, entity_type="Disease", confidence=0.8, extractor_revision="unit"
    )
    linker = EntityNormalizer(OntologyRegistry([entry]))
    assert linker.link(mention, tenant_id="unit").concept_id == "UNIT:archive-code"
    linker.registry.entries["UNIT"]["terms"]["archive-code"]["label"] = "changed"
    assert linker.link(mention, tenant_id="unit").linking_status == "NIL"


def test_snapshot_activation_cannot_approve_draft_relations_or_promote_research_lane():
    repo = AssertionRepository("sqlite://")
    repo.setup()
    a = assertion()
    repo.put(a)
    scope = GraphScope(tenant_id="unit", snapshot_id="staged-serving")
    snapshot = GraphSnapshot(
        scope=scope, corpus_manifest_sha256="a" * 64, extractor_revision="unit", ontology_versions={}, status="ready"
    )
    repo.save_snapshot(snapshot, [a.assertion_id])
    with pytest.raises(PermissionError):
        repo.activate_snapshot(
            scope=scope,
            expected_revision=0,
            actor_id="operator",
            roles={"graph_operator"},
            scopes={"kg:activate"},
            evidence_valid=lambda _: True,
        )

    assert not repo.snapshot_active(scope, 0)
    with pytest.raises(PermissionError):
        repo.activate_snapshot(
            scope=scope.model_copy(update={"lane": "draft_research"}),
            expected_revision=0,
            actor_id="operator",
            roles={"graph_operator"},
            scopes={"kg:activate"},
            evidence_valid=lambda _: True,
        )


def test_local_normalization_preserves_drug_strength_and_disease_subtype():
    linker = EntityNormalizer()

    def link(text, kind):
        return linker.link(
            Mention(surface=text, start=0, end=len(text), entity_type=kind, confidence=0.8, extractor_revision="unit"),
            tenant_id="unit",
        )

    assert link("metformin", "Drug").concept_id != link("metformin 500 mg", "Drug").concept_id
    assert link("type 1 diabetes", "Disease").concept_id != link("type 2 diabetes", "Disease").concept_id


def test_multihop_never_expands_through_retired_or_out_of_snapshot_evidence():
    import asyncio

    from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever
    from medical_ai.rag.domain.models import RetrievalFilters

    a = assertion()
    b = a.model_copy(
        update={
            "assertion_id": "unit-second",
            "subject": a.object,
            "object": a.object.model_copy(update={"concept_id": "LOCAL:c", "label": "archive gamma"}),
        }
    )
    projection_calls = []

    class Projection:
        def lookup(self, *, scope, concept_ids):
            assert scope.max_hops == 1
            projection_calls.append(concept_ids)
            return [a.assertion_id] if a.subject.concept_id in concept_ids else [b.assertion_id]

    class Assertions:
        retired = False

        def get_in_snapshot(self, scope, key):
            return None if self.retired else {a.assertion_id: a, b.assertion_id: b}[key]

    chunk = SimpleNamespace(
        tenant_id="unit",
        document_id="doc",
        chunk_id="chunk",
        text=a.evidence.quote,
        start_offset=0,
        metadata={"pipeline_version": "unit-v1", "license_id": "UNIT_PROTOCOL", "source_type": "unit"},
    )
    document = SimpleNamespace(
        tenant_id="unit",
        document_id="doc",
        raw_uri="unit://archive",
        governance=SimpleNamespace(version="1", approval_revision=0, is_retrievable=lambda: False),
    )
    repository = Assertions()
    retriever = GraphEvidenceRetriever(
        projection=Projection(),
        assertions=repository,
        documents=SimpleNamespace(get_document=lambda **_: document, get_chunks=lambda **_: [chunk]),
        scope=GraphScope(tenant_id="unit", snapshot_id="unit", lane="draft_research", max_hops=2),
        concepts=[a.subject],
    )

    def lookup(**filters):
        return asyncio.run(
            retriever.search(
                query="archive alpha",
                filters=RetrievalFilters(tenant_id="unit", **filters),
                limit=10,
            )
        )

    found = lookup()
    assert len(projection_calls) == 2
    assert [v["assertion_id"] for v in found[0].metadata["graph_support_paths"][-1]] == [a.assertion_id, b.assertion_id]
    assert not found[0].metadata["graph_path_is_clinical_inference"]
    projection_calls.clear()
    repository.retired = True
    assert lookup() == [] and len(projection_calls) == 1
    repository.retired = False
    assert lookup(source_types=("different-source",)) == []


def test_graph_path_provenance_survives_named_dense_first_fusion():
    from dataclasses import replace

    from medical_ai.rag.application.graph_retrieval import named_rank_fusion
    from medical_ai.rag.domain.models import RetrievalCandidate

    candidate = RetrievalCandidate(chunk_id="unit", tenant_id="unit", document_id="unit", content="archive")
    graph = replace(candidate, metadata={"graph_support_paths": [[{"assertion_id": "unit"}]]})
    merged = named_rank_fusion({"dense": [candidate], "graph": [graph]})
    assert merged[0].metadata["graph_support_paths"] == graph.metadata["graph_support_paths"]


def test_source_cluster_bootstrap_keeps_translations_and_shared_sources_together():
    from medical_ai.rag.evaluation.graph_metrics import source_cluster_intervals

    observations = [
        {"case_id": key, "mode": mode, "relevant_sources": sources, "mrr": score}
        for mode, score in (("dense", 1.0), ("graph_rag", 0.5))
        for key, sources in (
            ("en", ["source-a"]),
            ("vi", ["source-a"]),
            ("compound", ["source-a", "source-b"]),
            ("other", ["source-c"]),
        )
    ]
    report = source_cluster_intervals(observations, draws=100)
    assert report["graph_rag"]["source_clusters"] == 2
    assert report["graph_rag"]["paired_mrr_delta_vs_dense_95_ci"] == [-0.5, -0.5]
    assert report["dense"]["mrr_percentile_95_ci"] == [1.0, 1.0]


def test_serving_cannot_trust_a_verified_flag_without_registry_rights_and_release(tmp_path):
    import json

    scope = GraphScope(tenant_id="unit", snapshot_id="unit")
    snapshot = GraphSnapshot(
        scope=scope,
        corpus_manifest_sha256="a" * 64,
        extractor_revision="unit",
        ontology_versions={"UNIT": "unit-v1"},
        status="active",
        activation_revision=1,
    )
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(snapshot.model_dump_json())
    concept = assertion().subject.model_copy(
        update={
            "concept_id": "UNIT:invented",
            "namespace": "UNIT",
            "ontology_version": "unit-v1",
            "linking_status": "VERIFIED",
        }
    )
    (tmp_path / "concepts.json").write_text(json.dumps([concept.model_dump(mode="json")]))
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps({"serving_ontology_enabled": False, "entries": []}))
    with pytest.raises(PermissionError, match="terminology"):
        build_serving_graph(
            SimpleNamespace(
                kg_snapshot_manifest=str(snapshot_path), kg_password="unit", kg_ontology_registry=str(registry_path)
            ),
            None,
        )


def test_graph_tool_partial_topic_grade_clarifies_without_publishing_citations():
    from medical_ai.rag.domain.models import RetrievalCandidate

    class PartialGraph:
        scope = GraphScope(tenant_id="unit", snapshot_id="unit")

        async def search(self, **kwargs):
            # Nonclinical document-name fixture; it contains no medical relation or recommendation.
            return [
                RetrievalCandidate(
                    chunk_id="unit", document_id="unit", tenant_id="unit", content="Archive index for diabetes"
                )
            ]

    response = KnowledgeGraphTool(PartialGraph()).execute(
        AgentRequest(
            tenant_id="unit",
            message="Find separate diabetes and hypertension sources",
        )
    )
    assert response.error_code == "insufficient_evidence" and not response.citations
    assert response.data["grade"]["status"] == "partial_topic"
