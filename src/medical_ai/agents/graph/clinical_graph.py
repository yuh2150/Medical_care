from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from medical_ai.agents.graph.edges import route_after_aggregate
from medical_ai.agents.graph.nodes import (
    aggregate_results,
    apply_clinical_policy,
    build_plan,
    classify_intent,
    dispatch_step,
    execute_specialist,
)
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.agents.tools.registry import ToolRegistry


def build_clinical_graph(
    *, registry: ToolRegistry,
    policy: ClinicalPolicy,
    policy_engine: ClinicalPolicyEngine | None = None,
):
    """Compile a deterministic, bounded supervisor over the existing registry."""
    graph = StateGraph(AgentState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("build_plan", lambda state: build_plan(state, registry))
    graph.add_node("dispatch", lambda state: dispatch_step(state, registry, policy_engine))
    graph.add_node("execute", lambda state: execute_specialist(state, registry))
    graph.add_node("aggregate", aggregate_results)
    graph.add_node("verify", lambda state: apply_clinical_policy(state, policy))
    graph.add_edge(START, "classify_intent")
    graph.add_edge("classify_intent", "build_plan")
    graph.add_edge("build_plan", "dispatch")
    graph.add_edge("dispatch", "execute")
    graph.add_edge("execute", "aggregate")
    graph.add_conditional_edges(
        "aggregate",
        route_after_aggregate,
        {"dispatch": "dispatch", "verify": "verify"},
    )
    graph.add_edge("verify", END)
    return graph.compile()
