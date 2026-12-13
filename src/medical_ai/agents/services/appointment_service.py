"""Validate selected slots against observed and freshly queried Core availability."""

import json

from medical_ai.agents.domain.chat import ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.services.core_gateway import CoreGateway


class AppointmentService:
    def __init__(self, core: CoreGateway):
        self.core = core

    def ensure_available(self, call: ToolCall, token: str):
        args = call.arguments
        data = self.core.run("check_availability", {"doctorId": args.doctorId, "date": args.date}, token)
        if (
            not isinstance(data, dict)
            or data.get("planId") != args.planId
            or (args.timeSlot not in data.get("availableSlots", []))
        ):
            raise AgentError("slot_unavailable", 409)

    @staticmethod
    def validate_observed_slot(call: ToolCall, messages: list[dict]):
        """A booking must match an availability tool result, never invented model arguments."""
        pending = {}
        for item in messages:
            for tool in item.get("tool_calls", []):
                pending[tool["id"]] = tool["function"]
            if item["role"] != "tool":
                continue
            function = pending.get(item.get("tool_call_id"), {})
            if function.get("name") != "check_availability":
                continue
            args = json.loads(function["arguments"])
            result = json.loads(item["content"])
            selected = call.arguments
            if (
                isinstance(result, dict)
                and args.get("doctorId") == selected.doctorId
                and args.get("date") == selected.date
                and result.get("planId") == selected.planId
                and selected.timeSlot in result.get("availableSlots", [])
            ):
                return
        raise ValueError("No observed availability for this selection")
