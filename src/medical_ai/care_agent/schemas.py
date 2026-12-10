from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ToolName = Literal[
    "search_doctors",
    "search_facilities",
    "check_availability",
    "recommend_specialty",
    "book_appointment",
    "get_appointment",
    "reschedule_appointment",
    "cancel_appointment",
    "appointment_reminder",
    "check_payment_status",
    "collect_symptoms",
    "check_red_flags",
    "triage_patient",
    "calculate_bmi",
    "get_vital_signs",
    "get_medical_history",
    "check_allergies",
    "recommend_health_screening",
    "medical_rag_search",
    "verify_medical_claim",
    "query_knowledge_graph",
    "search_clinical_guidelines",
    "summarize_clinical_case",
    "suggest_differential_diagnosis",
    "draft_clinical_note",
    "request_human_review",
]
CLINICAL = frozenset(
    {
        "medical_rag_search",
        "verify_medical_claim",
        "query_knowledge_graph",
        "search_clinical_guidelines",
        "summarize_clinical_case",
        "suggest_differential_diagnosis",
        "draft_clinical_note",
        "request_human_review",
    }
)
HEALTH = frozenset(
    {
        "collect_symptoms",
        "check_red_flags",
        "triage_patient",
        "calculate_bmi",
        "get_vital_signs",
        "get_medical_history",
        "check_allergies",
        "recommend_health_screening",
    }
)
# Persisted or consequential operations are always staged outside the tool planner.
WRITES = frozenset(
    {
        "book_appointment",
        "reschedule_appointment",
        "cancel_appointment",
        "appointment_reminder",
        "collect_symptoms",
        "summarize_clinical_case",
        "draft_clinical_note",
        "request_human_review",
    }
)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Symptoms(StrictModel):
    description: str = Field(max_length=2000)
    onset: str | None = Field(default=None, max_length=200)
    severity: int | None = Field(default=None, ge=0, le=10)
    worsening: bool | None = None
    severeBreathingDifficulty: bool | None = None
    chestPain: bool | None = None
    strokeSigns: bool | None = None
    unconscious: bool | None = None
    severeBleeding: bool | None = None


class ToolArguments(StrictModel):
    query: str | None = Field(default=None, max_length=4000)
    specialtyId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    doctorId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    appointmentId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    orderId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    planId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    draftId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    patientId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    reviewerId: str | None = Field(default=None, pattern=r"^[a-fA-F0-9]{24}$")
    date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    timeSlot: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d-([01]\d|2[0-3]):[0-5]\d$")
    reason: str | None = Field(default=None, max_length=500)
    symptoms: Symptoms | None = None
    weightKg: float | None = Field(default=None, ge=1, le=500, allow_inf_nan=False)
    heightCm: float | None = Field(default=None, ge=30, le=250, allow_inf_nan=False)
    age: int | None = Field(default=None, ge=0, le=120)
    remindAt: str | None = Field(default=None, max_length=64)


REQUIRED = {
    "check_availability": ("doctorId", "date"),
    "book_appointment": ("doctorId", "planId", "date", "timeSlot"),
    "reschedule_appointment": ("appointmentId", "doctorId", "planId", "date", "timeSlot"),
    "cancel_appointment": ("appointmentId",),
    "get_appointment": ("appointmentId",),
    "appointment_reminder": ("appointmentId", "remindAt"),
    "check_payment_status": ("orderId",),
    "calculate_bmi": ("weightKg", "heightCm", "age"),
    "collect_symptoms": ("symptoms",),
    "check_red_flags": ("symptoms",),
    "triage_patient": ("symptoms",),
    "recommend_specialty": ("query",),
    "request_human_review": ("draftId", "reviewerId"),
    **{
        name: ("query",)
        for name in CLINICAL
        - {
            "summarize_clinical_case",
            "draft_clinical_note",
            "request_human_review",
        }
    },
    "recommend_health_screening": ("query",),
}


class ToolCall(StrictModel):
    tool: ToolName
    arguments: ToolArguments = Field(default_factory=ToolArguments)

    @model_validator(mode="after")
    def required_fields(self):
        missing = [key for key in REQUIRED.get(self.tool, ()) if getattr(self.arguments, key) in (None, "")]
        if missing:
            raise ValueError("Missing arguments: " + ", ".join(missing))
        return self


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, pattern=r"^[a-f0-9-]{36}$")
    action: ToolCall | None = None


class ConfirmRequest(StrictModel):
    confirmation_id: str = Field(pattern=r"^[a-f0-9-]{36}$")
    confirmed: Literal[True]

    @field_validator("confirmed", mode="before")
    @classmethod
    def explicit_boolean(cls, value):
        if value is not True:
            raise ValueError("Explicit boolean confirmation required")
        return value


class AgentResponse(StrictModel):
    conversation_id: str
    message_id: str
    agent: Literal["supervisor", "booking", "health_check", "clinical_assistant"]
    intent: str
    message: str
    status: str = "completed"
    structured_data: dict[str, Any] = Field(default_factory=dict)
    suggested_actions: list[str] = Field(default_factory=list)
    requires_confirmation: bool = False
    confirmation_id: str | None = None
    requires_human_review: bool = False
    review_id: str | None = None
    citations: list[Any] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
