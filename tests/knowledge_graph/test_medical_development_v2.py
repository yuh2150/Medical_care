"""Protocol fixtures only; no generated medical gold or approval evidence."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.graph.nodes import build_plan
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.knowledge_graph.application.association_model import (
    NativeAssociationModel,
    binary_metrics,
    pair_observations,
)
from medical_ai.knowledge_graph.application.semantic_linking import (
    LinearCandidateRanker,
    PiecewiseLinkCalibrator,
    SemanticContextualLinker,
)
from medical_ai.knowledge_graph.infrastructure.biomedical_ner import BiomedicalNerEnsemble
from medical_ai.rag.application.adaptive_graph import AdaptiveGraphRetriever
from medical_ai.rag.application.graph_retrieval import GraphHybridRetriever
from medical_ai.rag.domain.models import ProcessedQuery, RetrievalCandidate, RetrievalFilters
from tests.knowledge_graph.test_advancement import mention, terms


def test_nested_types_and_exact_symptom_typing_survive_specialist_ensemble():
    general = [mention("Archive Alpha", "Anatomy"), mention("Archive", "Symptom")]
    disease = [mention("Archive"), mention("Archive Alpha")]
    model = BiomedicalNerEnsemble(
        SimpleNamespace(revision="a", extract=lambda _: general),
        SimpleNamespace(revision="b", extract=lambda _: disease),
    )
    found = model.extract("Archive Alpha")
    assert {(m.surface, m.entity_type) for m in found} == {
        ("Archive Alpha", "Anatomy"),
        ("Archive", "Symptom"),
        ("Archive Alpha", "Disease"),
    }


def test_semantic_abstention_and_drug_strength_guard():
    linker = SemanticContextualLinker(terms(), SimpleNamespace())
    assert linker.rank(mention("Archive 500 mg", "Drug"), context="") == []
    assert linker.rank(mention("zz"), context="") == []
    linker.policy = {"minimum_score": 1.1, "minimum_margin": 1.0}
    assert linker.decide([{"code": "a", "score": 1.0}]) is None
    linker.policy = {"minimum_score": 0.9, "minimum_margin": 0.1}
    assert linker.decide([{"code": "a", "score": 0.99}, {"code": "b", "score": 0.98}]) is None


def test_source_abbreviation_expansion_rejects_conflicting_long_forms():
    linker = SemanticContextualLinker(terms(), SimpleNamespace())
    assert linker.expanded_surface("AA", "Archive Alpha (AA)") == ("Archive Alpha", True)
    assert linker.expanded_surface("AA", "Archive Alpha (AA); Archive Beta (AA)") == ("AA", False)


def test_json_ranker_and_calibration_reject_nonfinite_or_nonmonotone_models():
    with pytest.raises(ValueError):
        LinearCandidateRanker({"coefficients": [1] * 5, "intercept": float("nan")})
    with pytest.raises(ValueError):
        PiecewiseLinkCalibrator({"x": [0, 1], "y": [0.9, 0.1]})
    model = LinearCandidateRanker({"coefficients": [0] * 5, "intercept": 0})
    assert model.predict_proba([[1] * 5])[0].tolist() == [0.5, 0.5]


def test_relation_oracle_labels_do_not_turn_cooccurrence_into_positive_gold():
    text = "ArchiveAlpha beside ArchiveBeta."
    doc = {
        "document_id": "unit",
        "text": text,
        "mentions": [
            {"start": 0, "end": 12, "surface": "ArchiveAlpha", "native_type": "ChemicalEntity", "concepts": "a"},
            {
                "start": 20,
                "end": 31,
                "surface": "ArchiveBeta",
                "native_type": "DiseaseOrPhenotypicFeature",
                "concepts": "b",
            },
        ],
        "relations": [],
    }
    row = next(iter(pair_observations(doc)))
    assert not row["target"] and not row["eligible_span"]
    doc["relations"] = [{"infons": {"entity1": "a", "entity2": "b", "type": "Negative_Correlation"}}]
    assert not next(iter(pair_observations(doc)))["target"]
    doc["relations"][0]["infons"]["type"] = "Association"
    assert next(iter(pair_observations(doc)))["target"]
    assert NativeAssociationModel({"coefficients": [0] * 65536, "intercept": 20, "threshold": 0.5}).probabilities(
        [row]
    ) == [0.0]
    assert json.loads(json.dumps(binary_metrics([True, False], np.array([True, True]))))["fp"] == 1


class Backend:
    def __init__(self, values=(), error=None):
        self.values, self.error, self.calls = list(values), error, 0

    async def search(self, **kwargs):
        self.calls += 1
        if self.error:
            raise self.error
        return self.values


def retrieve(question, dense, graph, **kwargs):
    model = AdaptiveGraphRetriever(dense=dense, graph=graph, **kwargs)
    return asyncio.run(
        model.search_with_trace(
            query=ProcessedQuery(question, question, question, question), filters=RetrievalFilters(tenant_id="unit")
        )
    )


def test_adaptive_default_and_source_finding_preserve_dense_order_without_graph_calls():
    dense = Backend([RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")])
    graph = Backend(error=AssertionError("Graph must not run"))
    values, trace = retrieve("Archive overview", dense, graph, enabled=True)
    assert values == dense.values and trace["decision"] == "dense" and graph.calls == 0
    _, trace = retrieve("Symptoms of Archive", dense, graph)
    assert trace["reason"] == "graph_disabled" and graph.calls == 0


def test_adaptive_graph_outage_or_incomplete_path_keeps_dense_and_scope():
    candidate = RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")
    dense = Backend([candidate])
    values, trace = retrieve("Symptoms of Archive", dense, Backend(error=TimeoutError()), enabled=True)
    assert values == [candidate] and trace["decision"] == "dense_fallback"
    graph = Backend(
        [
            RetrievalCandidate(
                chunk_id="b",
                document_id="doc",
                tenant_id="unit",
                content="archive",
                retrieval_sources=("graph",),
                metadata={
                    "graph_support_paths": [
                        [{"evidence": {"tenant_id": "unit", "document_id": "doc", "chunk_id": "missing"}}]
                    ]
                },
            )
        ]
    )
    values, trace = retrieve("Symptoms of Archive", dense, graph, enabled=True)
    assert values == [candidate] and trace["attempts"][0]["complete_path_candidates"] == 0


def test_adaptive_complete_graph_bundle_can_fuse_without_claiming_clinical_support():
    candidate = RetrievalCandidate(
        chunk_id="a",
        document_id="doc",
        tenant_id="unit",
        content="archive",
        retrieval_sources=("graph",),
        metadata={
            "graph_support_paths": [[{"evidence": {"tenant_id": "unit", "document_id": "doc", "chunk_id": "a"}}]]
        },
    )
    values, trace = retrieve("Symptoms of Archive", Backend(), Backend([candidate]), enabled=True)
    assert len(values) == 1 and trace["decision"] == "graph_fusion"
    assert trace["clinical_support"] == "NOT_ASSESSED"


def test_adaptive_clarification_does_not_start_backend_calls():
    dense, graph = Backend(), Backend()
    values, trace = retrieve("tell me more", dense, graph, enabled=True)
    assert not values and trace["decision"] == "clarify" and dense.calls == graph.calls == 0


def test_adaptive_total_graph_deadline_preserves_already_retrieved_dense():
    class SlowGraph:
        async def search(self, **kwargs):
            await asyncio.sleep(1)
            return []

    candidate = RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")
    values, trace = retrieve("Symptoms of Archive", Backend([candidate]), SlowGraph(), enabled=True, timeout=0.1)
    assert values == [candidate] and trace["decision"] == "dense_fallback"


def test_graph_fusion_trace_records_backend_failure_per_request():
    candidate = RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")
    model = GraphHybridRetriever(dense=Backend([candidate]), sparse=Backend(error=RuntimeError()), graph=Backend())
    values, trace = asyncio.run(
        model.search_with_trace(
            query=ProcessedQuery("archive", "archive", "archive", "archive"), filters=RetrievalFilters(tenant_id="unit")
        )
    )
    assert len(values) == 1 and trace["dense_candidates"] == 1
    assert trace["bm25_error"] == "RuntimeError" and trace["raw_graph_candidates"] == 0


def test_agent_relational_probe_requires_existing_graph_tool_and_both_scopes():
    class Tool:
        name = "knowledge_graph_lookup"

        def execute(self, request):
            raise NotImplementedError

    registry = ToolRegistry([Tool()])
    request = AgentRequest(message="Symptoms of Archive", tenant_id="unit", scopes={"rag:read", "kg:read"})
    state = AgentState(request=request, intents=["rag"])
    assert build_plan(state, registry)["plan"][0].specialist == "knowledge_graph_lookup"
    state.request.scopes.remove("kg:read")
    assert build_plan(state, registry)["plan"][0].specialist == "rag"
