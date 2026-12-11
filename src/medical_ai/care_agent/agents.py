"""Specialists have fixed tool capabilities; all business validation remains in Core."""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

from medical_ai.care_agent.backend import Actor, CoreError
from medical_ai.care_agent.schemas import CLINICAL, HEALTH, ToolCall, ToolName

if TYPE_CHECKING:
    from medical_ai.care_agent.service import ToolRegistry


class Specialist:
    name: str
    capabilities: frozenset[str]

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(
        self, call: ToolCall, actor: Actor, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ):
        if call.tool not in self.capabilities:
            raise CoreError("specialist_tool_denied", 403)
        return self.registry.execute(call, actor, token, confirmed=confirmed, idempotency_key=idempotency_key)


class BookingAgent(Specialist):
    name = "booking"
    capabilities = frozenset(get_args(ToolName)) - CLINICAL - HEALTH


class HealthCheckAgent(Specialist):
    name = "health_check"
    capabilities = HEALTH | {"recommend_specialty"}

    def execute(
        self, call: ToolCall, actor: Actor, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ):
        if call.tool in {"triage_patient", "collect_symptoms"}:
            # Separate deterministic safety tool takes precedence over collection or assessment.
            flags = ToolCall(tool="check_red_flags", arguments=call.arguments)
            result = super().execute(flags, actor, token)
            if isinstance(result, dict) and result.get("urgency") == "emergency":
                return result
        return super().execute(call, actor, token, confirmed=confirmed)


class ClinicalAssistantAgent(Specialist):
    name = "clinical_assistant"
    capabilities = CLINICAL
