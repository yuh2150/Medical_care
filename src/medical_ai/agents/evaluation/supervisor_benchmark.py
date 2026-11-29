from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from medical_ai.agents.domain.models import AgentResponse


def evaluate_supervisor(
    cases: list[dict[str, Any]],
    execute: Callable[[dict[str, Any]], AgentResponse],
) -> dict[str, Any]:
    """Measure orchestration mechanics only; this is not a clinical-accuracy benchmark."""
    route_matches = tool_matches = workflow_successes = invalid_handoffs = unauthorized = 0
    latencies: list[float] = []
    tool_calls = 0
    for case in cases:
        started = time.perf_counter()
        response = execute(case)
        latencies.append((time.perf_counter() - started) * 1000)
        expected_tools = case["expected_specialists"]
        route_matches += response.status == case["expected_status"]
        tool_matches += response.specialists_used == expected_tools
        workflow_successes += response.status == case["expected_status"] and response.escalated == case["expected_escalated"]
        invalid_handoffs += any(item not in expected_tools for item in response.specialists_used)
        unauthorized += bool(case.get("expect_no_execution") and response.specialists_used)
        tool_calls += len(response.specialists_used)
    count = max(len(cases), 1)
    return {
        "benchmark_version": "ai03-supervisor-v1",
        "synthetic_cases": len(cases),
        "routing_accuracy": route_matches / count,
        "tool_selection_accuracy": tool_matches / count,
        "workflow_success_rate": workflow_successes / count,
        "invalid_handoff_rate": invalid_handoffs / count,
        "unauthorized_execution_rate": unauthorized / count,
        "average_latency_ms": sum(latencies) / count,
        "average_tool_calls": tool_calls / count,
        "provider_cost": None,
        "clinical_accuracy": None,
    }
