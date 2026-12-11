from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from typing import get_args
from uuid import NAMESPACE_URL, uuid4, uuid5

from medical_ai.care_agent.agents import BookingAgent, ClinicalAssistantAgent, HealthCheckAgent
from medical_ai.care_agent.backend import Actor, CoreClient, CoreError
from medical_ai.care_agent.schemas import (
    CLINICAL,
    HEALTH,
    WRITES,
    AgentResponse,
    ChatRequest,
    ToolCall,
    ToolName,
)
from medical_ai.care_agent.store import StateStore
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate

logger = logging.getLogger(__name__)

# Tool-specific projection prevents accidental disclosure/parameter smuggling.
FIELDS = {
    "search_doctors": {"query", "specialtyId"},
    "search_facilities": {"query", "specialtyId"},
    "check_availability": {"doctorId", "date"},
    "recommend_specialty": {"query", "symptoms"},
    "book_appointment": {"doctorId", "planId", "date", "timeSlot", "patientId", "reason"},
    "reschedule_appointment": {"appointmentId", "doctorId", "planId", "date", "timeSlot"},
    "cancel_appointment": {"appointmentId", "reason"},
    "get_appointment": {"appointmentId"},
    "appointment_reminder": {"appointmentId", "remindAt"},
    "check_payment_status": {"orderId", "patientId"},
    "calculate_bmi": {"weightKg", "heightCm", "age"},
    **{name: {"symptoms", "patientId"} for name in ("collect_symptoms", "check_red_flags", "triage_patient")},
    **{
        name: {"patientId"}
        for name in (
            "get_vital_signs",
            "get_medical_history",
            "check_allergies",
            "summarize_clinical_case",
            "draft_clinical_note",
        )
    },
    **{
        name: {"query"}
        for name in CLINICAL
        - {
            "summarize_clinical_case",
            "draft_clinical_note",
            "request_human_review",
        }
    },
    "request_human_review": {"draftId", "reviewerId"},
    "recommend_health_screening": {"query"},
}
assert set(FIELDS) == set(get_args(ToolName))


class ToolRegistry:
    def __init__(self, core: CoreClient, clinical_enabled: bool = False):
        self.core, self.clinical_enabled = core, clinical_enabled

    def authorize(self, call: ToolCall, actor: Actor):
        if call.tool in CLINICAL:
            if actor.role not in {"doctor", "admin"}:
                raise CoreError("clinical_role_required", 403)
            if not self.clinical_enabled:
                raise CoreError("clinical_features_await_review", 503)
        if call.tool in {"book_appointment", "reschedule_appointment", "cancel_appointment"} and (
            actor.role not in {"customer", "admin"}
        ):
            raise CoreError("booking_role_denied", 403)
        values = call.arguments.model_dump(exclude_none=True)
        if set(values) - FIELDS[call.tool]:
            raise CoreError("arguments_not_allowed_for_tool", 422)

    def execute(
        self, call: ToolCall, actor: Actor, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ):
        self.authorize(call, actor)
        if call.tool in WRITES and not confirmed:
            raise CoreError("confirmation_required", 409)
        started = time.monotonic()
        try:
            return self.core.run(
                call.tool,
                call.arguments.model_dump(exclude_none=True),
                token,
                confirmed=confirmed,
                idempotency_key=idempotency_key,
            )
        finally:
            # Deliberately exclude subject, credentials, arguments, text, results and exceptions.
            logger.info("care_tool name=%s elapsed_ms=%d", call.tool, (time.monotonic() - started) * 1000)


class Supervisor:
    def __init__(self, core: CoreClient, store: StateStore, *, clinical_enabled: bool = False):
        self.core, self.store = core, store
        self.registry = ToolRegistry(core, clinical_enabled)
        self.specialists = {
            agent.name: agent
            for agent in (
                BookingAgent(self.registry),
                HealthCheckAgent(self.registry),
                ClinicalAssistantAgent(self.registry),
            )
        }

    @staticmethod
    def group(tool: str):
        return "clinical_assistant" if tool in CLINICAL else "health_check" if tool in HEALTH else "booking"

    def response(self, conversation: str, **values) -> AgentResponse:
        return AgentResponse(conversation_id=conversation, message_id=str(uuid4()), **values)

    def save(self, actor: Actor, response: AgentResponse):
        self.store.append(actor.subject, response.conversation_id, response.model_dump())
        return response

    @staticmethod
    def emergency(payload: ChatRequest) -> bool:
        # Reuse the existing runtime's conservative guard; never infer a negative assessment.
        text = payload.message
        if payload.action:
            args = payload.action.arguments
            text += "\n" + (args.query or "") + "\n" + (args.reason or "")
            if args.symptoms:
                text += "\n" + args.symptoms.description
                if any(
                    getattr(args.symptoms, field) is True
                    for field in (
                        "severeBreathingDifficulty",
                        "chestPain",
                        "strokeSigns",
                        "unconscious",
                        "severeBleeding",
                    )
                ):
                    return True
        return MedicalSafetyGate().question_risk(text) == "emergency"

    def chat(self, payload: ChatRequest, actor: Actor, token: str):
        self.store.purge()
        conversation = payload.conversation_id
        if conversation:
            history, _ = self.store.read(actor.subject, conversation, "conversation")
        else:
            conversation = self.store.put(actor.subject, "conversation", {"responses": []})
            history = {"responses": []}
        emergency = self.emergency(payload) or any(r["status"] == "emergency" for r in history["responses"])
        if not emergency:
            # Reuse Core intake rules before routing; do not maintain a second copy.
            symptoms = {"description": payload.message}
            if payload.action:
                arguments = payload.action.arguments
                if arguments.symptoms:
                    symptoms = arguments.symptoms.model_dump(exclude_none=True)
                    symptoms["description"] += "\n" + payload.message
                symptoms["description"] += "\n" + (arguments.query or "") + "\n" + (arguments.reason or "")
            text = symptoms["description"]
            # Core's intake DTO accepts 2000 characters. Overlap keeps boundary phrases intact.
            for offset in range(0, max(1, len(text)), 1800):
                assessment = self.core.run(
                    "check_red_flags",
                    {
                        "symptoms": {**symptoms, "description": text[offset : offset + 2000]},
                    },
                    token,
                )
                emergency = isinstance(assessment, dict) and assessment.get("urgency") == "emergency"
                if emergency:
                    break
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
        call = payload.action or self.route(payload.message, actor)
        if call is None:
            return self.save(
                actor,
                self.response(
                    conversation,
                    agent="supervisor",
                    intent="clarification",
                    status="needs_information",
                    message="Hãy mô tả nhu cầu khám. Để đặt/đổi/hủy lịch, hãy chọn thao tác và lịch cụ thể trong bảng chức năng; tôi sẽ trình bày để bạn xác nhận.",
                    suggested_actions=["search_doctors", "triage_patient"],
                ),
            )
        self.registry.authorize(call, actor)
        if call.tool in WRITES:
            if call.tool in {"get_appointment", "cancel_appointment", "reschedule_appointment", "appointment_reminder"}:
                self.core.run("get_appointment", {"appointmentId": call.arguments.appointmentId}, token)
            if call.tool in {"book_appointment", "reschedule_appointment"}:
                self.availability(call, token)
            immutable = call.model_dump(exclude_none=True)
            confirmation = str(
                uuid5(NAMESPACE_URL, actor.subject + conversation + json.dumps(immutable, sort_keys=True))
            )
            try:
                _, status = self.store.read(actor.subject, confirmation, "confirmation")
                if status != "pending":
                    raise CoreError("identical_action_already_consumed", 409)
            except CoreError as exc:
                if exc.status != 404:
                    raise
                self.store.put(
                    actor.subject,
                    "confirmation",
                    {
                        "conversation_id": conversation,
                        "call": call.model_dump(exclude_none=True),
                    },
                    conversation,
                    confirmation,
                )
            return self.save(
                actor,
                self.response(
                    conversation,
                    agent=self.group(call.tool),
                    intent=call.tool,
                    status="pending_confirmation",
                    message="Vui lòng kiểm tra thông tin thao tác và xác nhận. Chưa thực hiện thay đổi.",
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

    @staticmethod
    def route(message: str, actor: Actor) -> ToolCall | None:
        text = unicodedata.normalize("NFC", message).casefold()
        # Conservative deterministic fallback. Ambiguous writes never become executable plans.
        if any(word in text for word in ("hủy", "đổi lịch", "đặt lịch", "cancel", "reschedule", "book appointment")):
            return None
        if any(word in text for word in ("dị ứng", "allerg")):
            return ToolCall(tool="check_allergies")
        if any(word in text for word in ("tiền sử", "medical history")):
            return ToolCall(tool="get_medical_history")
        if any(word in text for word in ("triệu chứng", "đau", "sốt", "symptom", "cough")):
            return ToolCall.model_validate(
                {"tool": "triage_patient", "arguments": {"symptoms": {"description": message}}}
            )
        if any(word in text for word in ("bác sĩ", "doctor", "chuyên khoa")):
            query = re.sub(r"^\s*(?:tìm\s+bác\s+sĩ|find\s+doctors?|search\s+doctors?)\s*", "", message,
                           flags=re.IGNORECASE).strip(" ?!.")
            return ToolCall.model_validate({"tool": "search_doctors", "arguments": {"query": query} if query else {}})
        if any(word in text for word in ("cơ sở", "bệnh viện", "facility")):
            return ToolCall.model_validate({"tool": "search_facilities", "arguments": {"query": message}})
        if any(word in text for word in ("hướng dẫn", "guideline", "y khoa", "evidence")):
            if actor.role not in {"doctor", "admin"}:
                raise CoreError("clinical_role_required", 403)
            return ToolCall.model_validate({"tool": "medical_rag_search", "arguments": {"query": message}})
        return None

    def availability(self, call: ToolCall, token: str):
        args = call.arguments
        data = self.core.run("check_availability", {"doctorId": args.doctorId, "date": args.date}, token)
        if (
            not isinstance(data, dict)
            or data.get("planId") != args.planId
            or (args.timeSlot not in data.get("availableSlots", []))
        ):
            raise CoreError("slot_unavailable", 409)

    def confirm(self, identity: str, actor: Actor, token: str):
        # Read and reauthorize before atomically consuming the immutable stored operation.
        pending, _ = self.store.read(actor.subject, identity, "confirmation")
        history, _ = self.store.read(actor.subject, pending["conversation_id"], "conversation")
        if any(r["status"] == "emergency" for r in history["responses"]):
            raise CoreError("emergency_workflow_active", 409)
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
            return self.save(actor, response)
        except Exception:
            # A network timeout may happen after Core committed. Never resubmit this action.
            self.store.finish(actor.subject, identity, "failed_or_unknown")
            raise

    def result(self, conversation: str, call: ToolCall, data):
        wrapped = data if isinstance(data, dict) else {"items": data}
        emergency = wrapped.get("urgency") == "emergency"
        requires_review = call.tool in CLINICAL or bool(wrapped.get("requiresClinicianReview"))
        message = wrapped.get("message") or wrapped.get("answer") or "Đã nhận kết quả từ hệ thống MedicalCare."
        status = "emergency" if emergency else "completed"
        if wrapped.get("status") in {"refused", "insufficient_evidence", "failed", "pending_review", "draft"}:
            status = wrapped["status"]
        citations = wrapped.get("citations", [])
        if not isinstance(citations, list):
            raise CoreError("core_invalid_citations")
        return self.response(
            conversation,
            agent=self.group(call.tool),
            intent=call.tool,
            message=str(message),
            status=status,
            structured_data=wrapped,
            requires_human_review=requires_review,
            review_id=str(wrapped.get("_id") or wrapped.get("id")) if call.tool == "request_human_review" else None,
            citations=citations,
        )
