"""Select relevant capabilities; authorization is enforced independently by the registry and Core."""

from __future__ import annotations

import re
import unicodedata

from medical_ai.agents.domain.chat import CLINICAL, HEALTH, ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.domain.identity import Actor


def relevant_tools(message: str, history: dict, available: set[str]) -> set[str]:
    def group(text):
        text = unicodedata.normalize("NFC", text).casefold()
        if any(
            term in text
            for term in (
                "rag",
                "kiểm chứng",
                "knowledge graph",
                "đồ thị tri thức",
                "hướng dẫn điều trị",
                "tài liệu y khoa",
                "bệnh án",
                "chẩn đoán phân biệt",
                "ca bệnh",
                "kiểm duyệt",
                "guideline",
                "clinical",
            )
        ):
            return "clinical"
        if any(
            term in text
            for term in (
                "lịch",
                "khám",
                "bác sĩ",
                "cơ sở",
                "bệnh viện",
                "thanh toán",
                "appointment",
                "doctor",
                "facility",
                "payment",
            )
        ):
            return "booking"
        if any(
            term in text
            for term in (
                "triệu chứng",
                "đau",
                "sốt",
                "dị ứng",
                "tiền sử",
                "bmi",
                "chỉ số",
                "symptom",
                "allerg",
                "history",
                "sức khỏe",
            )
        ):
            return "health"
        return None

    routing_text = message
    selected = group(message)
    if selected is None:
        for turn in reversed(history.get("turns", [])):
            for item in reversed(turn):
                if item["role"] == "user":
                    selected = group(item["content"])
                    if selected:
                        routing_text = item["content"]
                        break
            if selected:
                break
    if selected == "clinical":
        names = CLINICAL | {"get_medical_history", "get_vital_signs", "check_allergies", "check_red_flags"}
    elif selected == "health":
        names = HEALTH | {"recommend_specialty", "search_doctors"}
    else:
        # Keep each model request small enough for constrained gateway quotas.
        text = unicodedata.normalize("NFC", routing_text).casefold()
        names = {"search_doctors", "check_availability", "book_appointment"}
        symptom_text = text.replace("không có triệu chứng", "")
        if any(term in symptom_text for term in ("đau", "sốt", "triệu chứng", "symptom", "chuyên khoa")):
            names |= {"recommend_specialty", "check_red_flags"}
        if any(term in text for term in ("hủy", "cancel")):
            names = {"get_appointment", "cancel_appointment"}
        elif any(term in text for term in ("đổi lịch", "reschedule")):
            names = {"get_appointment", "reschedule_appointment", "check_availability", "search_doctors"}
        elif any(term in text for term in ("nhắc lịch", "remind")):
            names = {"get_appointment", "appointment_reminder"}
        elif any(term in text for term in ("thanh toán", "payment")):
            names = {"check_payment_status"}
        elif any(term in text for term in ("trạng thái", "lịch hẹn", "appointment status")):
            names.add("get_appointment")
        if any(term in text for term in ("cơ sở", "bệnh viện", "facility")):
            names.add("search_facilities")
        if any(term in text for term in ("dị ứng", "allerg")):
            names.add("check_allergies")
    return (names | {"check_red_flags"}) & available


def agent_group(tool: str) -> str:
    return "clinical_assistant" if tool in CLINICAL else "health_check" if tool in HEALTH else "booking"


def route_without_model(message: str, actor: Actor) -> ToolCall | None:
    text = unicodedata.normalize("NFC", message).casefold()
    # Conservative deterministic fallback. Ambiguous writes never become executable plans.
    if any(word in text for word in ("hủy", "đổi lịch", "đặt lịch", "cancel", "reschedule", "book appointment")):
        return None
    if any(word in text for word in ("dị ứng", "allerg")):
        return ToolCall(tool="check_allergies")
    if any(word in text for word in ("tiền sử", "medical history")):
        return ToolCall(tool="get_medical_history")
    if any(word in text for word in ("triệu chứng", "đau", "sốt", "symptom", "cough")):
        return ToolCall.model_validate({"tool": "triage_patient", "arguments": {"symptoms": {"description": message}}})
    if any(word in text for word in ("bác sĩ", "doctor", "chuyên khoa")):
        query = re.sub(
            r"^\s*(?:tìm\s+bác\s+sĩ|find\s+doctors?|search\s+doctors?)\s*", "", message, flags=re.IGNORECASE
        ).strip(" ?!.")
        return ToolCall.model_validate({"tool": "search_doctors", "arguments": {"query": query} if query else {}})
    if any(word in text for word in ("cơ sở", "bệnh viện", "facility")):
        return ToolCall.model_validate({"tool": "search_facilities", "arguments": {"query": message}})
    if any(word in text for word in ("hướng dẫn", "guideline", "y khoa", "evidence")):
        if actor.role not in {"doctor", "admin"}:
            raise AgentError("clinical_role_required", 403)
        return ToolCall.model_validate({"tool": "medical_rag_search", "arguments": {"query": message}})
    return None
