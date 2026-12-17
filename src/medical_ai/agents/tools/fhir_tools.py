from __future__ import annotations

from typing import Protocol

from medical_ai.agents.domain.models import AgentRequest, ToolResult


class FhirAdapterPort(Protocol):
    """External clinical-data adapter contract; no implementation exists in this phase."""

    def read_patient_context(self, *, tenant_id: str, subject_id: str) -> dict: ...


class FhirTool:
    name = "fhir"
    allowed_roles = frozenset({"clinician", "admin", "service"})
    required_scopes = frozenset({"patient:read"})
    risk_level = "high"

    def __init__(self, adapter: FhirAdapterPort) -> None:
        self._adapter = adapter

    def execute(self, request: AgentRequest) -> ToolResult:
        return ToolResult(
            tool_name=self.name,
            status="unavailable",
            data={"reason": "FHIR integration is not configured in this deployment"},
            error_code="capability_unavailable",
        )


def create_fhir_tool_if_ready(
    *, adapter: FhirAdapterPort | None, configuration_valid: bool, compliance_ready: bool
) -> FhirTool | None:
    """Avoid registering FHIR until a real adapter and operational controls exist."""
    if adapter is None or not configuration_valid or not compliance_ready:
        return None
    return FhirTool(adapter)
