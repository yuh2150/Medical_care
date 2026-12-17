"""TTL-bound owner-scoped search concepts; image candidates are never confirmed diagnoses."""

from __future__ import annotations

import re
import time
from hashlib import sha256
from threading import Lock

from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.ml.skin.taxonomy import skin22_mapping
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
        message = request.message.casefold()
        named_skin = tuple(
            row["label"]
            for row in skin22_mapping()
            if any(
                re.search(r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)", message)
                for name in (row["label"].replace("_", " "), row["name_en"], row["name_vi"])
            )
        )[:5]
        with self._lock:
            self._sessions = {k: v for k, v in self._sessions.items() if v[0] > now}
            prior = self._sessions.get(key)
            if request.image_uri or request.image_uris:
                # A new upload supersedes the previous image context even if it later fails validation/inference.
                self._sessions.pop(key, None)
            elif entities or named_skin:
                if len(self._sessions) >= self.maximum and key not in self._sessions:
                    self._sessions.pop(next(iter(self._sessions)))
                self._sessions[key] = (now + self.ttl, entities or named_skin, False)
            elif (
                prior
                and prior[2]
                and re.search(
                    r"\b(?:bệnh (?:này|đó|trên)|tình trạng (?:này|đó)|nó|triệu chứng|phòng ngừa|điều trị|chữa|nói thêm|this disease|this condition|it|symptoms|treatment|prevention|tell me more)\b",
                    message,
                )
            ):
                return request.model_copy(update={"skin_evidence_candidates": list(prior[1])})
            elif prior and request.message.casefold().startswith(("what about", "and ", "còn ", "vậy ", "thế ")):
                if len(request.message) > 3600:
                    return request
                return request.model_copy(
                    update={"message": request.message + "\nSearch concepts: " + "; ".join(prior[1])}
                )
        return request

    def remember_skin(self, request, results):
        if not request.conversation_id or not request.user_id:
            return
        skin = next((r for r in results if r.tool_name == "ml_inference" and r.status == "success"), None)
        allowed = {row["label"] for row in skin22_mapping()} - {"Unknown_Normal"}
        labels = tuple(
            dict.fromkeys(
                prediction["class"]
                for image in (skin.data.get("images", []) if skin else [])
                if image.get("status") in {"REQUIRES_REVIEW", "LOW_CONFIDENCE"}
                and image.get("calibration_status") == "CALIBRATED"
                for prediction in image.get("top_predictions", [])
                if prediction.get("class") in allowed and prediction.get("calibrated_confidence") is not None
            )
        )[:5]
        key = self._key(request.tenant_id, request.user_id, request.conversation_id)
        with self._lock:
            now = time.monotonic()
            self._sessions = {k: v for k, v in self._sessions.items() if v[0] > now}
            self._sessions.pop(key, None)
            if labels:
                if len(self._sessions) >= self.maximum:
                    self._sessions.pop(next(iter(self._sessions)))
                self._sessions[key] = (now + self.ttl, labels, True)

    def clear(self, *, tenant_id: str, subject_id: str, conversation_id: str) -> None:
        with self._lock:
            self._sessions.pop(self._key(tenant_id, subject_id, conversation_id), None)
