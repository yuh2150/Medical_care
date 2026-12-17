from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from typing import Protocol

from medical_ai.agents.domain.models import AgentRequest, AuthorizationDecision, SpecialistContext, ToolResult


class AgentTool(Protocol):
    name: str
    allowed_roles: frozenset[str]
    required_scopes: frozenset[str]
    risk_level: str

    def execute(self, request: AgentRequest) -> ToolResult: ...


class ToolRegistry:
    """Role-and-scope allow-list enforced before every tool invocation."""

    def __init__(self, tools: list[AgentTool], *, max_workers: int = 8) -> None:
        self._tools = {tool.name: tool for tool in tools}
        self._max_workers = max(1, int(max_workers))
        self._executor: ThreadPoolExecutor | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_workers,
                thread_name_prefix="medical-ai-tool",
            )
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def has(self, tool_name: str) -> bool:
        return tool_name in self._tools

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def authorize(self, *, tool_name: str, request: AgentRequest) -> AuthorizationDecision:
        tool = self._tools.get(tool_name)
        if tool is None:
            return AuthorizationDecision(tool_name=tool_name, allowed=False, reason="Tool is not registered")
        if not request.roles.intersection(tool.allowed_roles):
            return AuthorizationDecision(tool_name=tool_name, allowed=False, reason="Role is not allowed for this tool")
        missing = tool.required_scopes.difference(request.scopes)
        if missing:
            return AuthorizationDecision(
                tool_name=tool_name, allowed=False, reason=f"Missing required scopes: {', '.join(sorted(missing))}"
            )
        return AuthorizationDecision(tool_name=tool_name, allowed=True, reason="Allowed")

    def execute(
        self,
        *,
        tool_name: str,
        request: AgentRequest,
        context: SpecialistContext | None = None,
    ) -> ToolResult:
        decision = self.authorize(tool_name=tool_name, request=request)
        if not decision.allowed:
            return ToolResult(tool_name=tool_name, status="rejected", data={"reason": decision.reason}, error_code="authorization_denied")
        tool = self._tools[tool_name]
        max_attempts = 1 + request.retry_limit if getattr(tool, "idempotent", False) else 1
        executor = self._get_executor()
        for attempt in range(1, max_attempts + 1):
            target = getattr(tool, "execute_with_context", None)
            future = executor.submit(target, request, context) if target else executor.submit(tool.execute, request)
            try:
                result = future.result(timeout=request.tool_timeout_seconds)
                return result.model_copy(update={"attempts": attempt})
            except TimeoutError:
                future.cancel()
                return ToolResult(
                    tool_name=tool_name,
                    status="failed",
                    data={"reason": "Tool timeout"},
                    error_code="timeout",
                    attempts=attempt,
                )
            except Exception:  # noqa: BLE001 - retain existing third-party failure boundary
                if attempt == max_attempts:
                    return ToolResult(
                        tool_name=tool_name,
                        status="failed",
                        data={"reason": "Tool dependency failed"},
                        error_code="dependency_error",
                        attempts=attempt,
                    )
        raise RuntimeError("Unreachable specialist retry state")
