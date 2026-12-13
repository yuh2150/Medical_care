from __future__ import annotations

from typing import TYPE_CHECKING

from medical_ai.agents.domain.chat import ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.domain.identity import Actor

if TYPE_CHECKING:
    from medical_ai.agents.tools.core_registry import CoreToolRegistry


class Specialist:
    name: str
    capabilities: frozenset[str]

    def __init__(self, registry: CoreToolRegistry):
        self.registry = registry

    def execute(
        self, call: ToolCall, actor: Actor, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ):
        if call.tool not in self.capabilities:
            raise AgentError("specialist_tool_denied", 403)
        return self.registry.execute(call, actor, token, confirmed=confirmed, idempotency_key=idempotency_key)
