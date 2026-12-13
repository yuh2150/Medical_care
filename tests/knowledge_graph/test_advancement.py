"""Nonclinical protocol regressions; these fixtures are not medical evaluation labels."""

import asyncio
import json
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from medical_ai.agents.domain.models import AgentRequest, PlanStep, ToolResult
from medical_ai.agents.graph.edges import route_after_aggregate
from medical_ai.agents.graph.nodes import execute_specialist
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.knowledge_graph.application.path_validation import PathCitationValidator, complete_path_context
from medical_ai.knowledge_graph.application.relations import ContextRelationExtractor
from medical_ai.knowledge_graph.application.seeds import EntitySeedResolver
from medical_ai.knowledge_graph.application.terminology import ContextualEntityLinker, DraftTerminologyIndex
from medical_ai.knowledge_graph.domain.models import Mention
from medical_ai.rag.application.graph_retrieval import GraphHybridRetriever
from medical_ai.rag.domain.models import ProcessedQuery, RetrievalCandidate, RetrievalFilters
from tests.knowledge_graph.test_invariants import assertion


def terms():
    entries = {
        "a": {
            "label": "Archive Alpha",
            "aliases": ["archive"],
            "vi_aliases": ["Kho A"],
            "entity_types": ["Disease"],
            "definition": "river stream",
        },
        "b": {
            "label": "Archive Beta",
            "aliases": ["archive"],
            "entity_types": ["Disease"],
            "definition": "financial ledger",
        },
    }
    return {
        "namespace": "UNIT",
        "version": "unit-v1",
        "rights_verified": True,
        "aliases_reviewed": False,
        "terms": entries,
        "sha256": sha256(json.dumps(entries, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
    }


def mention(text, kind="Disease"):
    return Mention(surface=text, start=0, end=len(text), entity_type=kind, confidence=0.8, extractor_revision="unit")


def test_draft_contextual_linking_synonyms_ambiguity_and_strength_do_not_grant_approval():
    index = DraftTerminologyIndex(terms())
    linker = ContextualEntityLinker(index)
    assert linker.link(mention("Kho A"), tenant_id="unit").linking_status == "CANDIDATE"
    assert linker.link(mention("archive"), tenant_id="unit").linking_status == "NIL"
    assert linker.link(mention("archive 500 mg", "Drug"), tenant_id="unit").linking_status == "NIL"
    payload = terms()
    payload["terms"]["a"]["label"] = "tampered"
    with pytest.raises(PermissionError):
        DraftTerminologyIndex(payload)


def extract(text, names):
    fixture = assertion()
    mentions, concepts = [], []
    for i, (surface, kind) in enumerate(names):
        start = text.index(surface)
        mentions.append(mention(surface, kind).model_copy(update={"start": start, "end": start + len(surface)}))
        concepts.append(
            fixture.subject.model_copy(update={"concept_id": f"LOCAL:{i}", "entity_type": kind, "label": surface})
        )
    evidence = fixture.evidence.model_copy(
        update={"quote": text, "end": len(text), "chunk_sha256": sha256(text.encode()).hexdigest()}
    )
    return ContextRelationExtractor().extract(text, mentions, concepts, evidence)


def test_explicit_list_keeps_header_and_exact_newline_spans():
    text = "The symptoms of ArchiveAlpha include:\n\nArchiveBeta\n\nArchiveGamma."
    values = extract(text, [("ArchiveAlpha", "Disease"), ("ArchiveBeta", "Symptom"), ("ArchiveGamma", "Symptom")])
    assert len(values) == 2 and {a.predicate for a in values} == {"HAS_SYMPTOM"}
    assert all(text[a.evidence.start : a.evidence.end] == a.evidence.quote for a in values)


def test_passive_treatment_conditional_population_and_uppercase_negation_are_preserved():
    values = extract(
        "If needed, ArchiveAlpha is treated with ArchiveBeta in children.",
        [("ArchiveAlpha", "Disease"), ("ArchiveBeta", "Drug")],
    )
    assert len(values) == 1 and values[0].subject.label == "ArchiveBeta"
    assert values[0].polarity == "UNCERTAIN" and values[0].context_cues["population"] == ("children",)
    negated = extract(
        "ArchiveAlpha is NOT associated with ArchiveBeta.", [("ArchiveAlpha", "Disease"), ("ArchiveBeta", "Disease")]
    )
    assert negated[0].polarity == "NEGATED" and negated[0].context_cues["negation"] == ("NOT",)
    assert (
        extract("ArchiveAlpha alongside ArchiveBeta.", [("ArchiveAlpha", "Disease"), ("ArchiveBeta", "Disease")]) == []
    )


def test_entity_seeds_use_observed_aliases_and_bridge_only_same_tenant():
    concept = assertion().subject
    resolver = EntitySeedResolver([concept], mention_aliases={concept.concept_id: ["Kho A"]})
    assert resolver.resolve("Kho A", tenant_id="unit") == [concept.concept_id]
    assert resolver.resolve("overview", tenant_id="unit", bridge_texts=("archive alpha",)) == [concept.concept_id]
    assert resolver.resolve("Kho A", tenant_id="foreign") == []


def test_context_truncation_invalidates_whole_path_without_discarding_dense_evidence():
    a = RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")
    path = [{"evidence": {"tenant_id": "unit", "document_id": "doc", "chunk_id": key}} for key in ("a", "b")]
    graph = replace(a, retrieval_sources=("graph",), metadata={"graph_support_paths": [path]})
    assert complete_path_context([graph]) == []
    dense = replace(graph, retrieval_sources=("dense", "graph"))
    safe = complete_path_context([dense])
    assert safe[0].retrieval_sources == ("dense",) and not safe[0].metadata


def test_ordinary_document_metadata_cannot_forge_a_graph_support_path():
    candidate = RetrievalCandidate(
        chunk_id="a",
        document_id="doc",
        tenant_id="unit",
        content="archive",
        retrieval_sources=("dense",),
        metadata={"language": "en", "graph_support_paths": "forged"},
    )
    selected = complete_path_context([candidate])
    assert selected[0].metadata == {"language": "en"} and selected[0].content == "archive"


def test_path_citation_revalidates_each_assertion_and_rejects_tampered_spans_or_missing_citations():
    a = assertion()
    candidate = RetrievalCandidate(chunk_id=a.evidence.chunk_id, document_id="doc", tenant_id="unit", content="archive")
    retriever = SimpleNamespace(
        scope=SimpleNamespace(tenant_id="unit"),
        assertions=SimpleNamespace(get_in_snapshot=lambda scope, key: a if key == a.assertion_id else None),
        _validated_candidate=lambda *args: candidate,
    )
    validator = PathCitationValidator(retriever)
    path = [{"assertion_id": a.assertion_id, "evidence": a.evidence.model_dump(mode="json"), "context_cues": {}}]
    args = {
        "filters": RetrievalFilters(tenant_id="unit"),
        "cited_chunk_ids": {"chunk"},
        "claim_polarity": "ASSERTED",
        "quoted_context": "",
    }
    assert validator.validate(path, **args)
    assert not validator.validate(path, **{**args, "cited_chunk_ids": set()})
    assert not validator.validate(path * 2, **args)
    path[0]["evidence"]["quote"] = "tampered"
    assert not validator.validate(path, **args)


def test_sparse_and_graph_outage_preserve_dense_baseline():
    candidate = RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")

    class Dense:
        async def search(self, **kwargs):
            return [candidate]

    class Unavailable:
        async def search(self, **kwargs):
            raise RuntimeError("unit dependency failure")

    retriever = GraphHybridRetriever(dense=Dense(), sparse=Unavailable(), graph=Unavailable())
    found = asyncio.run(
        retriever.search(
            query=ProcessedQuery("archive", "archive", "archive", "archive"), filters=RetrievalFilters(tenant_id="unit")
        )
    )
    assert len(found) == 1 and found[0].retrieval_sources == ("dense",)


def test_authorized_graph_miss_adds_one_bounded_rag_fallback_without_relaxing_policy():
    class Miss:
        name = "knowledge_graph_lookup"
        allowed_roles = frozenset({"service"})
        required_scopes = frozenset({"kg:read", "rag:read"})
        risk_level = "low"

        def execute(self, request):
            return ToolResult(tool_name=self.name, status="rejected", error_code="insufficient_evidence")

    class Rag(Miss):
        name = "rag"

    request = AgentRequest(
        message="graph lookup archive", tenant_id="unit", roles={"service"}, scopes={"kg:read", "rag:read"}
    )
    state = AgentState(
        request=request,
        selected_tool="knowledge_graph_lookup",
        plan=[PlanStep(specialist="knowledge_graph_lookup", reason_code="unit")],
    )
    result = execute_specialist(state, ToolRegistry([Miss(), Rag()]))
    updated = state.model_copy(update=result)
    assert [step.specialist for step in updated.plan] == ["knowledge_graph_lookup", "rag"]
    assert route_after_aggregate(updated) == "dispatch"


def test_opposed_assertion_signal_requires_current_membership_review_and_tenant():
    from medical_ai.knowledge_graph.domain.models import GraphScope, GraphSnapshot
    from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository

    repo = AssertionRepository("sqlite://")
    repo.setup()
    a = assertion()
    # Protocol fixture only: no source, ontology or clinical corpus is approved.
    b = a.model_copy(update={"assertion_id": "opposed-unit", "polarity": "NEGATED"})
    repo.put(a)
    repo.put(b)
    scope = GraphScope(tenant_id="unit", snapshot_id="unit", lane="draft_research")
    repo.save_snapshot(
        GraphSnapshot(scope=scope, corpus_manifest_sha256="a" * 64, extractor_revision="unit", ontology_versions={}),
        [a.assertion_id, b.assertion_id],
    )
    assert repo.opposed(scope, a) == []
    for action, actor, revision in (("submit", "submitter", 0), ("approve", "reviewer", 1)):
        repo.transition(
            tenant_id="unit",
            assertion_id=b.assertion_id,
            expected_revision=revision,
            action=action,
            actor_id=actor,
            roles={"knowledge_manager", "clinical_reviewer"},
            evidence_valid=lambda _: True,
        )
    assert [value.assertion_id for value in repo.opposed(scope, a)] == [b.assertion_id]
    assert repo.opposed(scope.model_copy(update={"tenant_id": "foreign"}), a) == []
    repo.retire_document("unit", "doc")
    assert repo.opposed(scope, a) == []


def test_graph_evidence_success_hands_off_to_canonical_rag_without_treating_paths_as_answers():
    class Found:
        name = "knowledge_graph_lookup"
        allowed_roles = frozenset({"service"})
        required_scopes = frozenset({"kg:read", "rag:read"})
        risk_level = "low"

        def execute(self, request):
            return ToolResult(tool_name=self.name, status="success", data={"clinical_support": "NOT_ESTABLISHED"})

    class Rag(Found):
        name = "rag"

    state = AgentState(
        request=AgentRequest(
            message="graph lookup archive", tenant_id="unit", roles={"service"}, scopes={"kg:read", "rag:read"}
        ),
        selected_tool="knowledge_graph_lookup",
        plan=[PlanStep(specialist="knowledge_graph_lookup", reason_code="unit")],
    )
    result = execute_specialist(state, ToolRegistry([Found(), Rag()]))
    assert result["plan"][-1].reason_code == "graph_grounded_rag"
    assert result["tool_results"][-1].data["clinical_support"] == "NOT_ESTABLISHED"
    assert not result["citations"]
