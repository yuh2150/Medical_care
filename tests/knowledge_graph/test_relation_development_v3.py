"""Protocol-only fixtures, never medical evaluation labels."""

import asyncio
from types import SimpleNamespace

import pytest

from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.tools.knowledge_graph_tool import KnowledgeGraphTool
from medical_ai.knowledge_graph.application.relation_development import contextual_pairs, exact_threshold
from medical_ai.knowledge_graph.domain.models import GraphScope
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever
from medical_ai.rag.domain.models import RetrievalFilters


def test_exact_pr_selection_can_use_low_scores_without_lowering_precision_gate():
    rows = [{"target": True, "eligible_span": True}, {"target": False, "eligible_span": True}]
    best, gate = exact_threshold(rows, [0.02, 0.01])
    assert best["f1"] == 1 and best["threshold"] == 0.02
    assert gate is None  # support<20, even perfect two-case fixture cannot pass gate
    with pytest.raises(ValueError):
        exact_threshold(rows, [0.02, 0.01], required_precision=0.9)


def test_context_windows_keep_exact_source_markers_and_do_not_create_cooccurrence_gold():
    text = "ArchiveAlpha is associated with ArchiveBeta."
    document = {
        "document_id": "protocol",
        "text": text,
        "mentions": [
            {"surface": "ArchiveAlpha", "start": 0, "end": 12, "native_type": "ChemicalEntity", "concepts": "A"},
            {
                "surface": "ArchiveBeta",
                "start": text.index("ArchiveBeta"),
                "end": text.index("ArchiveBeta") + 11,
                "native_type": "DiseaseOrPhenotypicFeature",
                "concepts": "B",
            },
        ],
        "relations": [],
    }
    row = next(contextual_pairs(document))
    assert not row["target"] and row["eligible_span"]
    assert row["windows"][0]["quote"] == text
    assert "[CHEMICAL] ArchiveAlpha" in row["features_text"]
    assert "[DISEASE] ArchiveBeta" in row["features_text"]
    assert text[row["windows"][0]["start"] : row["windows"][0]["end"]] == row["windows"][0]["quote"]


def test_relation_probability_and_outbox_budget_fail_closed():
    with pytest.raises(ValueError):
        exact_threshold([{"target": True, "eligible_span": True}], [float("nan")])
    repository = AssertionRepository("sqlite://")
    repository.setup()
    with pytest.raises(ValueError):
        repository.drain(lambda *_: None, tenant_id="", limit=1)
    with pytest.raises(ValueError):
        repository.drain(lambda *_: None, tenant_id="protocol", limit=101)


def test_graph_dependency_trace_is_per_request_and_does_not_expose_raw_error():
    class Unavailable:
        def lookup(self, **kwargs):
            raise RuntimeError("private-backend-details")

    retriever = GraphEvidenceRetriever(
        projection=Unavailable(),
        assertions=None,
        documents=None,
        scope=GraphScope(tenant_id="protocol", snapshot_id="protocol", lane="serving"),
        concepts=[],
        seed_resolver=SimpleNamespace(resolve=lambda *args, **kwargs: ["LOCAL:protocol"]),
    )
    values, trace = asyncio.run(
        retriever.search_with_trace(query="archive", filters=RetrievalFilters(tenant_id="protocol"), limit=5)
    )
    assert values == [] and trace["decision"] == "dependency_error"
    assert "private-backend-details" not in str(trace)
    _, foreign = asyncio.run(
        retriever.search_with_trace(query="archive", filters=RetrievalFilters(tenant_id="foreign"), limit=5)
    )
    assert foreign["decision"] == "refuse" and foreign["seed_count"] == 0
    assert trace["decision"] == "dependency_error"


@pytest.mark.parametrize(
    "outcome,error,decision",
    [
        ("dependency_error", "dependency_error", "dense_fallback_or_abstain"),
        ("timeout", "timeout", "dense_fallback_or_abstain"),
        ("conflicting_evidence", "insufficient_evidence", "refuse"),
    ],
)
def test_graph_tool_preserves_typed_outcomes_and_conflict_refusal(outcome, error, decision):
    class TraceRetriever:
        scope = SimpleNamespace(lane="serving")

        async def search_with_trace(self, **kwargs):
            return [], {"decision": outcome}

    result = KnowledgeGraphTool(TraceRetriever()).execute(
        AgentRequest(message="Symptoms of Archive", tenant_id="protocol")
    )
    assert result.status == "rejected" and result.error_code == error
    assert result.data["decision"] == decision
    assert result.data["requires_review"] == (outcome == "conflicting_evidence")
