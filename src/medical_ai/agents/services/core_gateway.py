"""Business-system port. The HTTP implementation lives in care_agent.backend."""

from typing import Protocol


class CoreGateway(Protocol):
    def run(
        self, tool: str, arguments: dict, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ): ...
