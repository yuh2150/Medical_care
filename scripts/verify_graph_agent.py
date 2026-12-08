"""Real LangGraph and canonical GraphRAG must refuse the unapproved research graph."""

import json
from pathlib import Path
from uuid import uuid4

from medical_ai.agents.application.run_agent import RunAgent
from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.tools.knowledge_graph_tool import KnowledgeGraphTool
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.knowledge_graph.domain.models import Concept, GraphSnapshot
from medical_ai.knowledge_graph.infrastructure.neo4j import Neo4jGraphStore
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.rag.application.graph_retrieval import GraphEvidenceRetriever, GraphHybridRetriever
from scripts.knowledge_graph_status import kg_task
from scripts.knowledge_runtime import attach_runtime


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    root = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    frozen = json.loads(root.joinpath("result.json").read_text(encoding="utf-8"))
    runtime = attach_runtime(checkpoint_path=frozen["checkpoint_path"])
    snapshot = GraphSnapshot.model_validate_json(root.joinpath("snapshot.json").read_text())
    concepts = [
        Concept.model_validate(r) for r in json.loads(root.joinpath("concepts.json").read_text(encoding="utf-8"))
    ]
    repo = AssertionRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    projection = Neo4jGraphStore(
        "bolt://127.0.0.1:57687", username="neo4j", password="isolated-graph-test-only", lane="serving"
    )
    scope = snapshot.scope.model_copy(update={"lane": "serving"})
    graph = GraphEvidenceRetriever(
        projection=projection, assertions=repo, documents=runtime["repository"], scope=scope, concepts=concepts
    )
    tool = KnowledgeGraphTool(graph)
    registry = ToolRegistry([tool])
    events = []
    agent = RunAgent(registry=registry, policy=ClinicalPolicy(), audit_sink=events.append, agentic_rag_enabled=True)
    cases = []
    for question in ["knowledge graph asthma", "graph lookup hypertension", "đồ thị tri thức về bệnh lao"]:
        request = AgentRequest(
            message=question,
            tenant_id=scope.tenant_id,
            user_id="isolated-graph-agent",
            roles={"clinical_user"},
            scopes={"kg:read", "rag:read"},
        )
        response = agent.execute(request)
        assert response.escalated and not response.citations
        assert response.specialists_used == ["knowledge_graph_lookup"]
        cases.append(
            {"query": question, "selected_tools": response.specialists_used, "status": response.status, "citations": 0}
        )
    denied = registry.execute(tool_name=tool.name, request=request.model_copy(update={"scopes": {"rag:read"}}))
    assert denied.error_code == "authorization_denied"
    invalid = agent.tool_calling.execute(
        {
            "call_id": "invalid-cypher",
            "name": "knowledge_graph_lookup",
            "arguments": {"cypher": "MATCH (n) DETACH DELETE n"},
        },
        request,
    )
    assert invalid.error_code == "invalid_request"
    runtime["service"]._retriever = GraphHybridRetriever(dense=runtime["dense"], sparse=runtime["sparse"], graph=graph)
    answer = runtime["service"].answer(tenant_id=scope.tenant_id, question="general diabetes information")
    assert answer.insufficient_evidence and not answer.citations and runtime["llm"].calls == 0
    result = {
        "transport": "Actual LangGraph with real Neo4j and PostgreSQL; internal test identity, not external user authentication",
        "cases": cases,
        "explicit_graph_tool_selection_accuracy": 1.0,
        "evaluation_scope": "Three explicit routing regressions; not clinical intent validation",
        "missing_scope_denied": True,
        "arbitrary_cypher_argument_denied": True,
        "draft_graph_leaked_to_agent": False,
        "canonical_graph_rag_refused_unapproved_sources": True,
        "actual_clinical_approvals": 0,
        "generation_calls": 0,
        "graph_default_enabled": False,
    }
    output = Path("artifacts/evidence/knowledge_graph/agent") / uuid4().hex
    output.mkdir(parents=True)
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for task in ["KG-012", "KG-013", "KG-014"]:
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(path)],
            details=result,
            blockers=[
                "Canonical/Agent integration and negative serving tests implemented; positive clinical acceptance needs approved assertions, verified terminology and independent clinical cases"
            ],
        )
    print(json.dumps(result, ensure_ascii=True), flush=True)
    projection.close()


if __name__ == "__main__":
    main()
