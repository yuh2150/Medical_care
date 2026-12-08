"""TTL-bound owner-scoped concept memory; no messages, answers or patient facts."""

from __future__ import annotations

import time
from hashlib import sha256
from threading import Lock

from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.rag.application.medical_query import medical_entities


class ConceptConversationMemory:
    def __init__(self, *, ttl_seconds: float = 900, maximum_sessions: int = 1024):
        if ttl_seconds <= 0 or maximum_sessions < 1:
            raise ValueError("Memory bounds invalid")
        self.ttl, self.maximum = ttl_seconds, maximum_sessions
        self._sessions = {}
        self._lock = Lock()

    @staticmethod
    def _key(tenant, subject, conversation):
        return sha256(f"{tenant}\0{subject}\0{conversation}".encode()).hexdigest()

    def resolve(self, request):
        if not request.conversation_id or ClinicalPolicyEngine().preflight(request):
            return request
        if not request.user_id:
            raise ValueError("Conversation requires authenticated subject")
        key = self._key(request.tenant_id, request.user_id, request.conversation_id)
        now = time.monotonic()
        entities = tuple(dict.fromkeys(item.canonical for item in medical_entities(request.message)))[:8]
        with self._lock:
            self._sessions = {k: v for k, v in self._sessions.items() if v[0] > now}
            prior = self._sessions.get(key)
            if entities:
                if len(self._sessions) >= self.maximum and key not in self._sessions:
                    self._sessions.pop(next(iter(self._sessions)))
                self._sessions[key] = (now + self.ttl, entities)
            elif prior and request.message.casefold().startswith(("what about", "and ", "còn ", "vậy ", "thế ")):
                if len(request.message) > 3600:
                    return request
                return request.model_copy(
                    update={"message": request.message + "\nSearch concepts: " + "; ".join(prior[1])}
                )
        return request

    def clear(self, *, tenant_id: str, subject_id: str, conversation_id: str) -> None:
        with self._lock:
            self._sessions.pop(self._key(tenant_id, subject_id, conversation_id), None)
