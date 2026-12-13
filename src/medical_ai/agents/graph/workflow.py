"""Conversation orchestration. Transport and Core HTTP wiring live in care_agent."""

from __future__ import annotations

import json

from medical_ai.agents.domain.chat import WRITES, AgentResponse, ChatRequest, ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.graph.chat_nodes import conversation_response, tool_response
from medical_ai.agents.memory.conversation_store import ConversationStore
from medical_ai.agents.memory.session_memory import emergency_active
from medical_ai.agents.policies.confirmation_policy import ConfirmationPolicy
from medical_ai.agents.policies.emergency_policy import EmergencyPolicy
from medical_ai.agents.services.appointment_service import AppointmentService
from medical_ai.agents.services.core_gateway import CoreGateway
from medical_ai.agents.services.triage_service import TriageService
from medical_ai.agents.specialized.booking_agent import BookingAgent
from medical_ai.agents.specialized.clinical_agent import ClinicalAssistantAgent
from medical_ai.agents.specialized.health_check_agent import HealthCheckAgent
from medical_ai.agents.supervisor.planner import ConversationPlanner, ToolPlanner
from medical_ai.agents.supervisor.router import agent_group, route_without_model
from medical_ai.agents.tools.core_registry import CoreToolRegistry


class ConversationWorkflow:
    def __init__(
        self,
        core: CoreGateway,
        store: ConversationStore,
        *,
        clinical_enabled: bool = False,
        planner: ToolPlanner | None = None,
    ):
        self.core, self.store, self.planner = core, store, planner
        self.registry = CoreToolRegistry(core, clinical_enabled)
        self.appointments, self.triage = AppointmentService(core), TriageService(core)
        self.confirmation = ConfirmationPolicy()
        self.specialists = {
            agent.name: agent
            for agent in (
                BookingAgent(self.registry),
                HealthCheckAgent(self.registry),
                ClinicalAssistantAgent(self.registry),
            )
        }

    group = staticmethod(agent_group)
    response = staticmethod(conversation_response)
    result = staticmethod(tool_response)
    route = staticmethod(route_without_model)
    emergency = staticmethod(EmergencyPolicy.detect)

    def availability(self, call: ToolCall, token: str):
        return self.appointments.ensure_available(call, token)

    def tool_schemas(self, actor: Actor) -> list[dict]:
        return self.registry.schemas(actor)

    def plan_chat(self, message: str, history: dict, conversation: str, actor: Actor, token: str):
        return ConversationPlanner(self.planner, self.registry, self.specialists, self.store).execute(
            message, history, conversation, actor, token
        )

    def save(self, actor: Actor, response: AgentResponse):
        self.store.append(actor.subject, response.conversation_id, response.model_dump())
        return response

    def chat(self, payload: ChatRequest, actor: Actor, token: str):
        self.store.purge()
        conversation = payload.conversation_id
        if conversation:
            history, _ = self.store.read(actor.subject, conversation, "conversation")
        else:
            conversation = self.store.put(actor.subject, "conversation", {"responses": []})
            history = {"responses": []}
        emergency = self.emergency(payload) or emergency_active(history)
        if not emergency:
            emergency = self.triage.emergency(payload, token)
        if emergency:
            return self.save(
                actor,
                self.response(
                    conversation,
                    agent="supervisor",
                    intent="emergency",
                    status="emergency",
                    message="Có dấu hiệu có thể cần cấp cứu. Hãy liên hệ dịch vụ cấp cứu địa phương hoặc đến khoa cấp cứu ngay; không chờ đặt lịch trực tuyến.",
                    structured_data={
                        "triage_level": "EMERGENCY",
                        "clinical_rule_version": "existing-safety-gate/1",
                        "review_status": "UNREVIEWED",
                        "booking_halted": True,
                    },
                ),
            )
        call = payload.action
        if call is None and self.planner is not None:
            planned = self.plan_chat(payload.message, history, conversation, actor, token)
            if isinstance(planned, AgentResponse):
                return self.save(actor, planned)
            call = planned
        if call is None:
            call = self.route(payload.message, actor)
        if call is None:
            return self.save(
                actor,
                self.response(
                    conversation,
                    agent="supervisor",
                    intent="clarification",
                    status="needs_information",
                    message="Hãy mô tả nhu cầu khám. Đặt lịch qua hội thoại cần cấu hình CARE_LLM_BASE_URL và CARE_LLM_MODEL; hiện bạn có thể dùng bảng chức năng.",
                    suggested_actions=["search_doctors", "triage_patient"],
                ),
            )
        self.registry.authorize(call, actor)
        if call.tool in WRITES:
            if call.tool in {"get_appointment", "cancel_appointment", "reschedule_appointment", "appointment_reminder"}:
                self.core.run("get_appointment", {"appointmentId": call.arguments.appointmentId}, token)
            if call.tool in {"book_appointment", "reschedule_appointment"}:
                self.availability(call, token)
            confirmation = self.confirmation.stage(call, actor, conversation, self.store)
            return self.save(
                actor,
                self.response(
                    conversation,
                    agent=self.group(call.tool),
                    intent=call.tool,
                    status="pending_confirmation",
                    message=(
                        f"Bạn xác nhận đặt lịch khám ngày {call.arguments.date}, "
                        f"khung giờ {call.arguments.timeSlot}? Chưa tạo cuộc hẹn."
                        if call.tool == "book_appointment"
                        else "Vui lòng kiểm tra thông tin thao tác và xác nhận. Chưa thực hiện thay đổi."
                    ),
                    requires_confirmation=True,
                    confirmation_id=confirmation,
                    structured_data={
                        "action": call.model_dump(exclude_none=True),
                        "expires_in_seconds": self.store.ttl,
                    },
                ),
            )
        result = self.specialists[self.group(call.tool)].execute(call, actor, token)
        return self.save(actor, self.result(conversation, call, result))

    def confirm(self, identity: str, actor: Actor, token: str):
        # Read and reauthorize before atomically consuming the immutable stored operation.
        pending, _ = self.store.read(actor.subject, identity, "confirmation")
        history, _ = self.store.read(actor.subject, pending["conversation_id"], "conversation")
        if emergency_active(history):
            raise AgentError("emergency_workflow_active", 409)
        call = ToolCall.model_validate(pending["call"])
        self.registry.authorize(call, actor)
        pending = self.store.claim(actor.subject, identity)
        try:
            if call.tool in {"book_appointment", "reschedule_appointment"}:
                self.availability(call, token)
            result = self.specialists[self.group(call.tool)].execute(
                call,
                actor,
                token,
                confirmed=True,
                idempotency_key=identity if call.tool == "book_appointment" else None,
            )
            response = self.result(pending["conversation_id"], call, result)
            self.store.finish(actor.subject, identity, "completed")
            if self.planner is not None:
                call_id = "confirmed_" + identity
                self.store.append_turn(
                    actor.subject,
                    pending["conversation_id"],
                    [
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": call_id,
                                    "type": "function",
                                    "function": {
                                        "name": call.tool,
                                        "arguments": call.arguments.model_dump_json(exclude_none=True),
                                    },
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False)},
                    ],
                )
            return self.save(actor, response)
        except Exception:
            # A network timeout may happen after Core committed. Never resubmit this action.
            self.store.finish(actor.subject, identity, "failed_or_unknown")
            raise
