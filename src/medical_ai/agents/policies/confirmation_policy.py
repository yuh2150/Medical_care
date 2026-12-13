"""Consequential actions require a one-shot confirmation of an immutable operation."""

import json
from uuid import NAMESPACE_URL, uuid5

from medical_ai.agents.domain.chat import WRITES, ToolCall
from medical_ai.agents.domain.errors import AgentError
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.memory.conversation_store import ConversationStore


class ConfirmationPolicy:
    @staticmethod
    def require(call: ToolCall, confirmed: bool):
        if call.tool in WRITES and not confirmed:
            raise AgentError("confirmation_required", 409)

    @staticmethod
    def stage(call: ToolCall, actor: Actor, conversation: str, store: ConversationStore) -> str:
        immutable = call.model_dump(exclude_none=True)
        identity = str(uuid5(NAMESPACE_URL, actor.subject + conversation + json.dumps(immutable, sort_keys=True)))
        try:
            _, status = store.read(actor.subject, identity, "confirmation")
            if status != "pending":
                raise AgentError("identical_action_already_consumed", 409)
        except AgentError as exc:
            if exc.status != 404:
                raise
            store.put(
                actor.subject,
                "confirmation",
                {"conversation_id": conversation, "call": immutable},
                conversation,
                identity,
            )
        return identity
