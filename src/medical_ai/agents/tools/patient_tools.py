from __future__ import annotations

from medical_ai.agents.domain.models import AgentRequest, ToolResult
from medical_ai.patients.domain import (
    PatientContextPort,
    authorize_patient_access,
    build_safe_summary,
)


class PatientContextTool:
    allowed_roles = frozenset({"patient", "clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"patient:read"})
    risk_level = "medium"
    idempotent = True

    def __init__(self, name: str, adapter: PatientContextPort) -> None:
        if name not in {
            "get_patient_profile", "get_patient_history", "get_patient_social_context", "get_patient_summary",
        }:
            raise ValueError("Unsupported patient context tool")
        self.name = name
        self._adapter = adapter

    def execute(self, request: AgentRequest) -> ToolResult:
        if not request.patient_id:
            return ToolResult(tool_name=self.name, status="rejected", data={"reason": "patient_id_required"},
                              error_code="invalid_request")
        projection = self._adapter.get(tenant_id=request.tenant_id, patient_id=request.patient_id)
        if projection is None:
            return ToolResult(tool_name=self.name, status="rejected", data={"reason": "patient_not_found"},
                              error_code="authorization_denied")
        access = authorize_patient_access(
            projection=projection, tenant_id=request.tenant_id, subject=request.user_id,
            roles=request.roles, scopes=request.scopes, purpose=request.purpose,
        )
        if not access.allowed:
            return ToolResult(tool_name=self.name, status="rejected", data={"reason": access.reason_code},
                              error_code="authorization_denied")
        if self.name == "get_patient_profile":
            data = {"demographics": projection.demographics, "source": projection.provenance.model_dump()}
        elif self.name == "get_patient_history":
            data = {
                "medical_history": projection.medical_history[:10], "medications": projection.medications[:10],
                "allergies": projection.allergies[:10], "source": projection.provenance.model_dump(),
            }
        elif self.name == "get_patient_social_context":
            data = {"social_context": projection.social_context, "source": projection.provenance.model_dump()}
        else:
            data = build_safe_summary(projection)
        return ToolResult(tool_name=self.name, status="success", data=data)
