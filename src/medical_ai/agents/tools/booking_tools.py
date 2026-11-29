from __future__ import annotations

from datetime import date

from medical_ai.agents.domain.models import AgentRequest, SpecialistContext, ToolResult
from medical_ai.bookings.domain import BookingDirectoryPort, InMemoryProposalStore
from medical_ai.patients.domain import PatientContextPort, authorize_patient_access


class BookingTool:
    allowed_roles = frozenset({"patient", "clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"appointments:read", "patient:read"})
    risk_level = "low"
    idempotent = True

    def __init__(
        self, name: str, directory: BookingDirectoryPort, store: InMemoryProposalStore,
        patients: PatientContextPort,
    ) -> None:
        if name not in {
            "search_specialties", "find_doctors", "get_available_slots",
            "create_booking_proposal", "get_booking_proposal_status",
        }:
            raise ValueError("Unsupported booking tool")
        self.name = name
        self._directory = directory
        self._store = store
        self._patients = patients

    def execute(self, request: AgentRequest) -> ToolResult:
        return self.execute_with_context(request, SpecialistContext())

    def execute_with_context(self, request: AgentRequest, context: SpecialistContext | None) -> ToolResult:
        if request.purpose != "appointment_booking":
            return self._reject("purpose_denied")
        if not request.patient_id or not request.user_id:
            return self._reject("patient_and_actor_required")
        patient = self._patients.get(tenant_id=request.tenant_id, patient_id=request.patient_id)
        if patient is None:
            return self._reject("patient_not_found")
        access = authorize_patient_access(
            projection=patient, tenant_id=request.tenant_id, subject=request.user_id,
            roles=request.roles, scopes=request.scopes, purpose=request.purpose,
        )
        if not access.allowed:
            return ToolResult(tool_name=self.name, status="rejected", data={"reason": access.reason_code},
                              error_code="authorization_denied")
        prior = [item for item in (context.prior_results if context else []) if item.status == "success"]
        if self.name == "search_specialties":
            if not request.specialty_query:
                return self._reject("specialty_query_required")
            items = self._directory.search_specialties(request.specialty_query)
            return self._success({"specialties": [item.model_dump() for item in items]})
        if self.name == "find_doctors":
            specialty_id = request.specialty_id or _prior_value(prior, "specialties", "specialty_id")
            if not specialty_id:
                return self._reject("specialty_not_found")
            items = self._directory.find_doctors(specialty_id)
            return self._success({"doctors": [item.model_dump() for item in items], "specialty_id": specialty_id})
        if self.name == "get_available_slots":
            doctor_id = request.doctor_id or _prior_value(prior, "doctors", "doctor_id")
            if not doctor_id or not request.appointment_date:
                return self._reject("doctor_and_date_required")
            try:
                appointment_date = date.fromisoformat(request.appointment_date)
            except ValueError:
                return self._reject("invalid_appointment_date")
            items = self._directory.get_slots(doctor_id, appointment_date)
            return self._success({"slots": [item.model_dump(mode="json") for item in items]})
        if self.name == "create_booking_proposal":
            slot_id = request.slot_id or _prior_value(prior, "slots", "slot_id")
            specialty_id = request.specialty_id or _prior_value(prior, "specialties", "specialty_id")
            slot_data = _prior_item(prior, "slots", "slot_id", slot_id)
            if not slot_id or not specialty_id or slot_data is None or not self._directory.slot_available(slot_id):
                return self._reject("slot_unavailable")
            slot = next(
                item for item in self._directory.get_slots(
                    str(slot_data["doctor_id"]), date.fromisoformat(str(slot_data["appointment_date"])),
                ) if item.slot_id == slot_id
            )
            proposal = self._store.create(
                tenant_id=request.tenant_id, patient_id=request.patient_id, actor_id=request.user_id,
                specialty_id=specialty_id, slot=slot,
            )
            return self._success({"proposal": proposal.model_dump(mode="json")})
        if not request.booking_proposal_id:
            return self._reject("proposal_id_required")
        proposal = self._store.get(request.booking_proposal_id)
        if (
            proposal is None or proposal.tenant_id != request.tenant_id
            or proposal.patient_id != request.patient_id or proposal.actor_id != request.user_id
        ):
            return self._reject("proposal_access_denied")
        return self._success({"proposal": proposal.model_dump(mode="json")})

    def _success(self, data: dict[str, object]) -> ToolResult:
        return ToolResult(tool_name=self.name, status="success", data=data)

    def _reject(self, reason: str) -> ToolResult:
        return ToolResult(tool_name=self.name, status="rejected", data={"reason": reason},
                          error_code="invalid_request")


def _prior_value(results: list[ToolResult], collection: str, field: str) -> str | None:
    for result in reversed(results):
        items = result.data.get(collection)
        if isinstance(items, list) and items and isinstance(items[0], dict) and items[0].get(field):
            return str(items[0][field])
    return None


def _prior_item(
    results: list[ToolResult], collection: str, field: str, expected: str | None,
) -> dict[str, object] | None:
    for result in reversed(results):
        items = result.data.get(collection)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and str(item.get(field)) == expected:
                    return item
    return None
