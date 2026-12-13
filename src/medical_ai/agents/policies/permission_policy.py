"""Authorize capabilities and tool-specific fields before every business-system call."""

from medical_ai.agents.domain.chat import CLINICAL, ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.domain.identity import Actor


class PermissionPolicy:
    @staticmethod
    def authorize(call: ToolCall, actor: Actor, *, clinical_enabled: bool, fields: dict):
        if call.tool in CLINICAL:
            if actor.role not in {"doctor", "admin"}:
                raise AgentError("clinical_role_required", 403)
            if not clinical_enabled:
                raise AgentError("clinical_features_await_review", 503)
        if call.tool in {"book_appointment", "reschedule_appointment", "cancel_appointment"} and (
            actor.role not in {"customer", "admin"}
        ):
            raise AgentError("booking_role_denied", 403)
        if set(call.arguments.model_dump(exclude_none=True)) - fields[call.tool]:
            raise AgentError("arguments_not_allowed_for_tool", 422)
