"""Bounded conversation planner over authorized specialist capabilities."""

from __future__ import annotations

import json
import time
from typing import Protocol

from pydantic import ValidationError

from medical_ai.agents.domain.chat import WRITES, ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.graph.chat_nodes import conversation_response, tool_response
from medical_ai.agents.memory.patient_context import validate_patient_target
from medical_ai.agents.memory.session_memory import messages as session_messages
from medical_ai.agents.services.appointment_service import AppointmentService
from medical_ai.agents.supervisor.router import agent_group, relevant_tools


class ToolPlanner(Protocol):
    def complete(self, messages: list[dict], tools: list[dict], *, timeout: float) -> dict: ...


class ConversationPlanner:
    def __init__(self, model: ToolPlanner, registry, specialists: dict, store):
        self.planner, self.registry, self.specialists, self.store = model, registry, specialists, store

    group = staticmethod(agent_group)
    result = staticmethod(tool_response)
    response = staticmethod(conversation_response)
    validate_observed_slot = staticmethod(AppointmentService.validate_observed_slot)

    def execute(self, message: str, history: dict, conversation: str, actor: Actor, token: str):
        """Bounded LLM/tool loop; all writes return to the existing confirmation workflow."""
        tools = self.registry.schemas(actor)
        relevant = relevant_tools(message, history, {item["function"]["name"] for item in tools})
        tools = [item for item in tools if item["function"]["name"] in relevant]
        allowed = {item["function"]["name"] for item in tools}
        previous = session_messages(history)
        turn = [{"role": "user", "content": message}]
        last_response = None
        deadline = time.monotonic() + 45
        for _ in range(6):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AgentError("planner_execution_budget_exhausted", 504)
            try:
                decision = self.planner.complete(previous + turn, tools, timeout=min(25, remaining))
            except AgentError as exc:
                if exc.code != "planner_invalid_tool_generation":
                    raise
                # Retry only failed model generation, inside the same budget; no tool was executed.
                turn.append(
                    {
                        "role": "system",
                        "content": "Tool generation failed. Call exactly one of these existing tools, "
                        "without inventing a combined name: " + ", ".join(sorted(allowed)),
                    }
                )
                continue
            turn.append(decision)
            calls = decision.get("tool_calls", [])
            if not calls:
                text = decision.get("content", "").strip()
                if not text:
                    raise AgentError("planner_empty_response", 503)
                self.store.append_turn(actor.subject, conversation, turn)
                if last_response is not None:
                    return last_response.model_copy(update={"message": text})
                return self.response(
                    conversation, agent="supervisor", intent="conversation", status="needs_information", message=text
                )
            if len(calls) != 1:
                raise AgentError("planner_invalid_tool_call", 422)
            raw = calls[0]
            try:
                name = raw["function"]["name"]
                if name not in allowed:
                    raise AgentError("planner_tool_denied", 403)
                call = ToolCall.model_validate({"tool": name, "arguments": json.loads(raw["function"]["arguments"])})
                self.registry.authorize(call, actor)
                validate_patient_target(call, previous + turn)
                if name in {"book_appointment", "reschedule_appointment"}:
                    self.validate_observed_slot(call, previous + turn)
            except (ValidationError, ValueError, KeyError, TypeError):
                turn.append(
                    {
                        "role": "tool",
                        "tool_call_id": raw["id"],
                        "content": json.dumps(
                            {
                                "error": "invalid_arguments_or_unobserved_slot",
                                "instruction": "Ask for missing information or query real data.",
                            }
                        ),
                    }
                )
                continue
            if name in WRITES:
                turn.append(
                    {
                        "role": "tool",
                        "tool_call_id": raw["id"],
                        "content": '{"status":"awaiting_user_confirmation","executed":false}',
                    }
                )
                self.store.append_turn(actor.subject, conversation, turn)
                return call
            result = self.specialists[self.group(name)].execute(call, actor, token)
            last_response = self.result(conversation, call, result)
            # Record the tool name/arguments in the assistant call, and its actual result in the tool message.
            turn.append({"role": "tool", "tool_call_id": raw["id"], "content": json.dumps(result, ensure_ascii=False)})
            if isinstance(result, dict) and result.get("urgency") == "emergency":
                self.store.append_turn(actor.subject, conversation, turn)
                return self.result(conversation, call, result)
            # These results already have a definitive server representation; avoid a model call
            # just to repeat them, especially on token-limited provider routes.
            if name in {"check_availability", "get_appointment", "check_payment_status"}:
                if name == "check_availability" and isinstance(result, dict):
                    slots = result.get("availableSlots", [])
                    text = (
                        f"Ngày {call.arguments.date} còn các khung giờ: {', '.join(slots)}. "
                        "Bạn muốn chọn khung giờ nào?"
                        if slots
                        else f"Ngày {call.arguments.date} chưa có giờ trống. Bạn muốn kiểm tra ngày khác không?"
                    )
                    last_response = last_response.model_copy(update={"message": text})
                elif name == "get_appointment" and isinstance(result, dict):
                    labels = {
                        "pending": "đang chờ xác nhận",
                        "confirmed": "đã xác nhận",
                        "cancelled": "đã hủy",
                        "completed": "đã hoàn tất",
                    }
                    text = "Trạng thái lịch hẹn: " + labels.get(result.get("status"), "xem chi tiết bên dưới") + "."
                    last_response = last_response.model_copy(update={"message": text})
                turn.append({"role": "assistant", "content": last_response.message})
                self.store.append_turn(actor.subject, conversation, turn)
                return last_response
        raise AgentError("planner_execution_budget_exhausted", 422)
