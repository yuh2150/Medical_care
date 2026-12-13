"""Explicit patient selection in a single conversation; Core still verifies access."""

from medical_ai.agents.domain.chat import ToolCall


def validate_patient_target(call: ToolCall, messages: list[dict]) -> None:
    if call.arguments.patientId and not any(
        call.arguments.patientId in item.get("content", "") for item in messages if item["role"] == "user"
    ):
        raise ValueError("Patient ID must be supplied by the caller")
