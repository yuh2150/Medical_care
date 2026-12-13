"""Single catalog of Core capabilities and provider function schemas."""

from typing import get_args

from medical_ai.agents.domain.chat import CLINICAL, REQUIRED, WRITES, ToolArguments, ToolName
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.tools.booking_tools import BOOKING_FIELDS
from medical_ai.agents.tools.clinical_tools import CLINICAL_FIELDS
from medical_ai.agents.tools.health_check_tools import HEALTH_FIELDS
from medical_ai.agents.tools.notification_tools import NOTIFICATION_FIELDS
from medical_ai.agents.tools.patient_tools import PATIENT_FIELDS

FIELDS = {**BOOKING_FIELDS, **HEALTH_FIELDS, **PATIENT_FIELDS, **CLINICAL_FIELDS, **NOTIFICATION_FIELDS}
assert set(FIELDS) == set(get_args(ToolName))


def tool_schemas(actor: Actor, *, clinical_enabled: bool = False) -> list[dict]:
    def compact(value):
        if isinstance(value, list):
            return [compact(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {key: compact(item) for key, item in value.items() if key not in {"title", "default"}}
        if "anyOf" in result:
            options = [item for item in result["anyOf"] if item != {"type": "null"}]
            if len(options) == 1:
                result = {**options[0], **{key: item for key, item in result.items() if key != "anyOf"}}
        return result

    schema = compact(ToolArguments.model_json_schema())
    tools = []
    for name, fields in FIELDS.items():
        if name in CLINICAL and (actor.role not in {"doctor", "admin"} or not clinical_enabled):
            continue
        if name == "recommend_health_screening" and not clinical_enabled:
            continue
        if name in {"book_appointment", "reschedule_appointment", "cancel_appointment"} and actor.role not in {
            "customer",
            "admin",
        }:
            continue
        properties = {
            key: schema["properties"][key]
            for key in sorted(fields)
            if key != "patientId" or actor.role in {"doctor", "admin"}
        }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": {
                        "search_doctors": "Find doctors by name/query or specialtyId; returns doctor IDs.",
                        "check_availability": "Get real free time slots and planId for one doctorId and date.",
                        "book_appointment": "Stage the user's selected doctor/date/slot for confirmation; does not book yet.",
                        "recommend_specialty": "Look up approved specialty routing and matching specialties for symptoms.",
                        "check_red_flags": "Check supplied symptoms for emergency flags; never infer missing answers.",
                    }.get(name, "Stage for user confirmation" if name in WRITES else "Read MedicalCare data"),
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": list(REQUIRED.get(name, ())),
                        "additionalProperties": False,
                        **({"$defs": schema["$defs"]} if "symptoms" in properties else {}),
                    },
                },
            }
        )
    return tools
