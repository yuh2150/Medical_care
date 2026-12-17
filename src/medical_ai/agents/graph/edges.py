"""Bounded graph routing after specialist results are aggregated."""

import time

from medical_ai.agents.graph.state import AgentState


def route_after_aggregate(state: AgentState) -> str:
    if (
        state.tool_results
        and state.tool_results[-1].status != "success"
        and not (
            state.tool_results[-1].tool_name == "knowledge_graph_lookup"
            and state.step_index < len(state.plan)
            and state.plan[state.step_index].reason_code == "graph_dense_fallback"
        )
        and not (
            (
                any(result.tool_name == "ml_inference" and result.status == "success" for result in state.tool_results)
                or state.request.skin_evidence_candidates
            )
            and state.tool_results[-1].tool_name in {"rag", "knowledge_graph_lookup"}
            and state.tool_results[-1].error_code in {"insufficient_evidence", "dependency_error", "timeout"}
            and state.tool_results[-1].data.get("decision") not in {"refuse", "conflicting_evidence"}
            and state.step_index < len(state.plan)
            and state.plan[state.step_index].reason_code == "skin_supporting_governed_evidence"
        )
    ):
        return "verify"
    if state.step_index < len(state.plan):
        if (
            state.step_count >= state.request.max_steps
            or len(state.tools_called) >= state.request.max_tool_calls
            or (state.deadline_monotonic and time.monotonic() >= state.deadline_monotonic)
        ):
            return "verify"
        return "dispatch"
    return "verify"
