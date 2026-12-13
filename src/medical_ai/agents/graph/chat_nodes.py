"""Pure response nodes for the conversational workflow."""

from uuid import uuid4

from medical_ai.agents.domain.chat import CLINICAL, AgentResponse, ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.supervisor.router import agent_group


def conversation_response(conversation: str, **values) -> AgentResponse:
    return AgentResponse(conversation_id=conversation, message_id=str(uuid4()), **values)


def tool_response(conversation: str, call: ToolCall, data):
    wrapped = data if isinstance(data, dict) else {"items": data}
    emergency = wrapped.get("urgency") == "emergency"
    requires_review = call.tool in CLINICAL or bool(wrapped.get("requiresClinicianReview"))
    message = wrapped.get("message") or wrapped.get("answer") or "Đã nhận kết quả từ hệ thống MedicalCare."
    status = "emergency" if emergency else "completed"
    if wrapped.get("status") in {"refused", "insufficient_evidence", "failed", "pending_review", "draft"}:
        status = wrapped["status"]
    citations = wrapped.get("citations", [])
    if not isinstance(citations, list):
        raise AgentError("core_invalid_citations")
    return conversation_response(
        conversation,
        agent=agent_group(call.tool),
        intent=call.tool,
        message=str(message),
        status=status,
        structured_data=wrapped,
        requires_human_review=requires_review,
        review_id=str(wrapped.get("_id") or wrapped.get("id")) if call.tool == "request_human_review" else None,
        citations=citations,
    )
