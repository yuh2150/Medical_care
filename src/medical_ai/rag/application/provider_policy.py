from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from medical_ai.rag.domain.models import RetrievedChunk

_ALLOWED_CLASSIFICATIONS = frozenset({"synthetic", "approved"})
_ALLOWED_MODES = frozenset({"blocked", *_ALLOWED_CLASSIFICATIONS})


@dataclass(frozen=True, slots=True)
class OutboundLlmPolicy:
    """Fail-closed policy for sending retrieved evidence to an outbound LLM.

    A runtime mode alone is not sufficient. Every retrieved chunk must carry the
    same explicit knowledge classification, preventing an enabled demo/provider
    configuration from sending restricted documents by accident.
    """

    mode: str = "blocked"
    provider: str = "unconfigured"
    allowed_providers: frozenset[str] = frozenset()
    allowed_tenants: frozenset[str] = frozenset()
    allowed_purposes: frozenset[str] = frozenset({"medical_knowledge"})

    _sensitive = re.compile(
        r"(?:\b(?:mrn|medical record|patient record|patient id|dob)\b|"
        r"\b\d{3}-\d{2}-\d{4}\b|\b\d{9,}\b|"
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
        r"\b(?:my patient|bệnh nhân|hồ sơ bệnh án)\b)",
        re.IGNORECASE,
    )

    def __post_init__(self) -> None:
        if self.mode not in _ALLOWED_MODES:
            raise ValueError("Outbound LLM policy must be blocked, synthetic, or approved")

    def authorize(
        self,
        contexts: list[RetrievedChunk],
        *,
        question: str,
        tenant_id: str,
        purpose: str,
    ) -> tuple[bool, str]:
        if self.mode == "blocked":
            return False, "provider_disabled"
        if self._sensitive.search(unicodedata.normalize("NFC", question)):
            return False, "sensitive_request"
        if self.provider not in self.allowed_providers:
            return False, "provider_not_allowlisted"
        if tenant_id not in self.allowed_tenants:
            return False, "tenant_not_allowlisted"
        if purpose not in self.allowed_purposes:
            return False, "purpose_not_allowlisted"
        if not contexts:
            return False, "no_evidence"
        if any(
            item.chunk.tenant_id != tenant_id
            or item.chunk.metadata.get("knowledge_classification") != self.mode
            or item.chunk.metadata.get("approval_status") != "approved"
            for item in contexts
        ):
            return False, "knowledge_not_approved_for_provider"
        if any(self._sensitive.search(unicodedata.normalize("NFC", item.chunk.text)) for item in contexts):
            return False, "sensitive_evidence"
        return True, "authorized"

    def authorize_resume(self, *, tenant_id: str, purpose: str) -> tuple[bool, str]:
        """Recheck immutable provider/tenant/purpose controls before a resumed generation."""
        if self.mode == "blocked":
            return False, "provider_disabled"
        if self.provider not in self.allowed_providers:
            return False, "provider_not_allowlisted"
        if tenant_id not in self.allowed_tenants:
            return False, "tenant_not_allowlisted"
        if purpose not in self.allowed_purposes:
            return False, "purpose_not_allowlisted"
        return True, "authorized"


def validate_knowledge_classification(value: str) -> str:
    if value not in {"restricted", *_ALLOWED_CLASSIFICATIONS}:
        raise ValueError("Knowledge classification must be restricted, synthetic, or approved")
    return value
