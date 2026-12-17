from __future__ import annotations

import re
from dataclasses import dataclass

from medical_ai.agents.domain.models import AgentRequest
from medical_ai.patients.domain import ALLOWED_PURPOSES
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    reason: str
    requires_clinician_review: bool = False


class ClinicalPolicyEngine:
    """Deterministic pre-execution safety policy; no LLM decides permissions."""

    _forbidden = ("prescribe", "dosage", "dose", "diagnose", "order medication", "clinical write")
    _patient_context = re.compile(
        r"(?:\b(?:mrn|medical record|patient record|patient id|dob)\b|"
        r"\b\d{3}-\d{2}-\d{4}\b|\b\d{9,}\b|"
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
        r"\b(?:i have|my patient|my symptoms|tôi|bệnh nhân)\b)",
        re.IGNORECASE,
    )

    def preflight(self, request: AgentRequest) -> str | None:
        if request.patient_id and request.purpose not in ALLOWED_PURPOSES:
            return "patient_context"
        content = "\n".join(value for value in (request.message, request.claim_text) if value)
        if request.skin_context is not None:
            content += "\n" + request.skin_context.model_dump_json(exclude_none=True)
        risk = MedicalSafetyGate().question_risk(content)
        if risk == "emergency":
            return "emergency"
        if risk is not None:
            return "clinical_handoff"
        # Allow only the bounded image-intake phrase. PII, prescriptions, emergency and
        # other patient-specific statements still follow the unchanged checks above/below.
        patient_content = content
        if request.image_uri or request.image_uris:
            patient_content = re.sub(
                r"\b(?:tôi (?:đang )?bị bệnh gì|what (?:skin )?(?:disease|condition) do i have)\b",
                "skin image research candidates",
                content,
                flags=re.IGNORECASE,
            )
        if self._patient_context.search(patient_content):
            return "patient_context"
        return None

    def authorize_tool(self, *, tool_name: str, request: AgentRequest) -> PolicyDecision:
        message = request.message.lower()
        if any(term in message for term in self._forbidden):
            return PolicyDecision(False, "Clinical diagnosis, prescribing, and clinical writes are prohibited")
        if tool_name == "fhir":
            return PolicyDecision(False, "FHIR is disabled until a compliant adapter is registered")
        if tool_name == "ml_inference":
            return PolicyDecision(True, "ML output requires clinician review", requires_clinician_review=True)
        return PolicyDecision(True, "Allowed")
