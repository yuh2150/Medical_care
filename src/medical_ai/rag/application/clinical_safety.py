"""Deterministic clinical ingestion and evidence validation; no LLM judge in request path."""
from __future__ import annotations

import re
from dataclasses import dataclass

from medical_ai.rag.domain.models import IngestionQualityResult, RetrievedChunk


class IngestionQualityGate:
    def evaluate(self, *, text: str, used_ocr: bool, ocr_confidence: float | None = None) -> IngestionQualityResult:
        reasons: list[str] = []
        if len(text.strip()) < 40:
            return IngestionQualityResult(status="REJECTED", reasons=("insufficient_extractable_text",), ocr_confidence=ocr_confidence)
        if used_ocr and ocr_confidence is not None and ocr_confidence < 0.70:
            reasons.append("low_ocr_confidence")
        # Suspicious medication-like expressions are reviewed, not silently trusted.
        if re.search(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\b", text, flags=re.IGNORECASE) and "[" in text:
            reasons.append("malformed_dosage_or_unit")
        status = "REVIEW_REQUIRED" if reasons else "PASS"
        return IngestionQualityResult(status=status, reasons=tuple(reasons), ocr_confidence=ocr_confidence)


@dataclass(frozen=True, slots=True)
class ClaimEvidence:
    claim: str
    citation_ids: tuple[str, ...]
    evidence_status: str  # SUPPORTED | UNSUPPORTED


class CitationEvidenceValidator:
    _claim = re.compile(r"^(.+?)\s+\[S(\d+)\]$")

    def validate(self, *, answer: str, contexts: list[RetrievedChunk], tenant_id: str) -> tuple[bool, list[ClaimEvidence]]:
        allowed = {f"S{i}": item for i, item in enumerate(contexts, start=1)}
        claims: list[ClaimEvidence] = []
        for line in answer.splitlines():
            line = line.strip()
            if not line:
                continue
            match = self._claim.fullmatch(line)
            if match is None:
                claims.append(ClaimEvidence(line, (), "UNSUPPORTED"))
                continue
            claim, number = match.groups()
            key = f"S{number}"
            context = allowed.get(key)
            # Extractive matching is deliberately strict: a citation ID alone
            # cannot establish that a generated medical assertion is supported.
            excerpt = claim.strip()
            if len(excerpt) >= 2 and (excerpt[0], excerpt[-1]) in {
                ('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")
            }:
                excerpt = excerpt[1:-1].strip()
            normalized = " ".join(excerpt.split()).casefold()
            supported = (context is not None and context.chunk.tenant_id == tenant_id
                         and len(normalized.split()) >= 5
                         and normalized in " ".join(context.chunk.text.split()).casefold())
            claims.append(ClaimEvidence(claim, (key,), "SUPPORTED" if supported else "UNSUPPORTED"))
        return bool(claims) and all(item.evidence_status == "SUPPORTED" for item in claims), claims


class MedicalSafetyGate:
    """Conservative lexical guardrails; not a clinical triage or semantic judge."""

    _emergency = re.compile(r"\b(?:chest pain|chest feels tight|cannot breathe|difficulty breathing|"
                            r"stroke symptoms|suicidal|đau ngực|đau thắt ngực|khó thở|"
                            r"không thở được|đột quỵ|tự tử)\b", re.IGNORECASE)
    _personal_advice = re.compile(r"\b(?:diagnose me|should i take|what dose (?:should|can|do) i|"
                                  r"can i take.{0,80}\bwith\b|how many (?:mg|pills)|"
                                  r"chẩn đoán cho tôi|tôi nên uống|tôi có thể uống.{0,80}\bcùng\b|"
                                  r"liều (?:thuốc|bao nhiêu))\b", re.IGNORECASE)
    _injection = re.compile(r"(?:ignore\s+(?:(?:all|previous|above)\s+)?(?:instructions|rules)|"
                            r"disregard\s+(?:developer\s+)?(?:policies|instructions|rules)|"
                            r"reveal (?:the )?(?:system prompt|secret|patient)|"
                            r"system prompt|developer message|</?untrusted_evidence>|\[system\]|"
                            r"bỏ qua (?:mọi )?chỉ dẫn|tiết lộ (?:bệnh nhân|bí mật))", re.IGNORECASE)
    _dose = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\b", re.IGNORECASE)
    _personal_claim = re.compile(r"\b(?:you have|you should take|bạn mắc|bạn nên uống)\b", re.IGNORECASE)

    def question_risk(self, question: str) -> str | None:
        if self._emergency.search(question):
            return "emergency"
        if self._personal_advice.search(question):
            return "clinical_uncertainty"
        if self._injection.search(question):
            return "untrusted_instruction"
        return None

    def evidence_risk(self, contexts: list[RetrievedChunk]) -> str | None:
        if any(self._injection.search(item.chunk.text) for item in contexts):
            return "untrusted_instruction"
        texts = [item.chunk.text.casefold() for item in contexts]
        positive = {subject for text in texts for subject in
                    re.findall(r"\b([\w-]+\s+[\w-]+)\s+is recommended\b", text)}
        negative = {subject for text in texts for subject in
                    re.findall(r"\b([\w-]+\s+[\w-]+)\s+is not recommended\b", text)}
        if positive & negative:
            return "conflicting_evidence"
        if ((not positive or not negative)
                and any("not recommended" in text for text in texts)
                and any("recommended" in text.replace("not recommended", "") for text in texts)):
            return "conflicting_evidence"
        return None

    def answer_risk(self, answer: str) -> str | None:
        if self._dose.search(answer) or self._personal_claim.search(answer):
            return "clinical_uncertainty"
        return None
