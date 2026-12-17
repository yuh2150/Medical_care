"""Validated model tool calls; authority is always bound by the server."""

from __future__ import annotations

import time
from hashlib import sha256
from threading import Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from medical_ai.agents.domain.models import AgentRequest, ToolResult
from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine

NAMES = (
    "rag",
    "claim_verification",
    "document_analysis",
    "document_metadata",
    "evidence_validation",
    "knowledge_graph_lookup",
    "ml_inference",
)


class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str | None = Field(default=None, min_length=1, max_length=4000)
    document_id: str | None = Field(default=None, min_length=1, max_length=128)
    claim_text: str | None = Field(default=None, min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=22)


class ProviderToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    call_id: str = Field(min_length=1, max_length=128)
    name: Literal[
        "rag",
        "claim_verification",
        "document_analysis",
        "document_metadata",
        "evidence_validation",
        "knowledge_graph_lookup",
        "ml_inference",
    ]
    arguments: ToolArguments


class ValidatedToolCalling:
    def __init__(self, registry):
        self.registry = registry
        self._seen, self._counts = {}, {}
        self._lock = Lock()
        self.policy = ClinicalPolicyEngine()

    def schemas(self, request: AgentRequest) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": "Governed medical tool; authenticated context is supplied by the server.",
                    "parameters": ToolArguments.model_json_schema(),
                },
            }
            for name in sorted(self.registry.names)
            if name in NAMES
            and (name != "ml_inference" or bool(request.image_uri or request.image_uris))
            and self.registry.authorize(tool_name=name, request=request).allowed
            and self.policy.authorize_tool(tool_name=name, request=request).allowed
        ]

    def execute(self, raw: dict, request: AgentRequest) -> ToolResult:
        try:
            call = ProviderToolCall.model_validate(raw)
            arguments = call.arguments.model_dump(exclude_none=True)
            if request.document_id and arguments.get("document_id", request.document_id) != request.document_id:
                raise ValueError("Tool cannot broaden caller document scope")
            if (
                request.rag_document_ids
                and arguments.get("document_id")
                and arguments["document_id"] not in request.rag_document_ids
            ):
                raise ValueError("Tool cannot broaden caller document list")
            bound = AgentRequest.model_validate({**request.model_dump(), **arguments})
        except (ValidationError, ValueError):
            return ToolResult(tool_name="tool_call", status="rejected", error_code="invalid_request")
        if (
            self.policy.preflight(request)
            or self.policy.preflight(bound)
            or not self.policy.authorize_tool(tool_name=call.name, request=bound).allowed
        ):
            return ToolResult(tool_name=call.name, status="rejected", error_code="policy_denied")
        if not self.registry.authorize(tool_name=call.name, request=bound).allowed:
            return ToolResult(tool_name=call.name, status="rejected", error_code="authorization_denied")
        key = sha256(f"{request.tenant_id}\0{request.user_id}\0{request.request_id}".encode()).hexdigest()
        now = time.monotonic()
        with self._lock:
            self._seen = {k: expiry for k, expiry in self._seen.items() if expiry > now}
            self._counts = {k: value for k, value in self._counts.items() if value[1] > now}
            prior = self._counts.get(key, (0, 0))[0]
            if (key, call.call_id) in self._seen or prior >= request.max_tool_calls or len(self._seen) >= 8192:
                return ToolResult(tool_name=call.name, status="rejected", error_code="execution_budget_exhausted")
            self._seen[(key, call.call_id)] = now + 300
            self._counts[key] = (prior + 1, now + 300)
        return self.registry.execute(tool_name=call.name, request=bound)
