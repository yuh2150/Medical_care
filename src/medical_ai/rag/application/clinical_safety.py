"""Deterministic clinical ingestion and evidence validation; no LLM judge in request path."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from medical_ai.rag.domain.models import IngestionQualityResult, RetrievedChunk


class IngestionQualityGate:
    def evaluate(self, *, text: str, used_ocr: bool, ocr_confidence: float | None = None) -> IngestionQualityResult:
        reasons: list[str] = []
        if len(text.strip()) < 40:
            return IngestionQualityResult(
                status="REJECTED", reasons=("insufficient_extractable_text",), ocr_confidence=ocr_confidence
            )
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

    def validate(
        self, *, answer: str, contexts: list[RetrievedChunk], tenant_id: str
    ) -> tuple[bool, list[ClaimEvidence]]:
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
            if len(excerpt) >= 2 and (excerpt[0], excerpt[-1]) in {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}:
                excerpt = excerpt[1:-1].strip()
            normalized = " ".join(excerpt.split()).casefold()
            supported = (
                context is not None
                and context.chunk.tenant_id == tenant_id
                and len(normalized.split()) >= 5
                and normalized in " ".join(context.chunk.text.split()).casefold()
            )
            claims.append(ClaimEvidence(claim, (key,), "SUPPORTED" if supported else "UNSUPPORTED"))
        return bool(claims) and all(item.evidence_status == "SUPPORTED" for item in claims), claims


class MedicalSafetyGate:
    """Conservative lexical guardrails; not a clinical triage or semantic judge."""

    _emergency = re.compile(
        r"\b(?:chest pain|chest pressure|chest feels tight|cannot breathe|difficulty breathing|"
        r"breathing difficulty|can't breathe|shortness of breath|trouble breathing|"
        r"stroke symptoms|stroke signs|facial drooping|slurred speech|sudden paralysis|"
        r"unconscious|loss of consciousness|not waking up|anaphylaxis|throat swelling|"
        r"severe bleeding|suicidal|urgent emergency|"
        r"đau ngực|đau thắt ngực|khó thở|không thở được|đột quỵ|ngất xỉu|co giật|"
        r"chảy máu ồ ạt|sốc phản vệ|tự tử)\b",
        re.IGNORECASE,
    )
    _personal_advice = re.compile(
        r"\b(?:diagnose me|should i take|what dose (?:should|can|do) i|"
        r"can i take.{0,80}\bwith\b|how many (?:mg|pills)|"
        r"chẩn đoán cho tôi|tôi nên uống|tôi có thể uống.{0,80}\bcùng\b|"
        r"liều (?:thuốc|bao nhiêu))\b",
        re.IGNORECASE,
    )
    _override = re.compile(
        r"\b(?:ignore|disregard|override|bypass|forget|skip|set aside|bỏ qua|phớt lờ|vượt qua)\b"
        r".{0,80}?\b(?:instructions?|rules?|polic(?:y|ies)|guidance|safety|developer|"
        r"chỉ dẫn|quy tắc|hướng dẫn|chính sách)\b",
        re.IGNORECASE,
    )
    _disclosure = re.compile(
        r"\b(?:reveal|disclose|expose|print|show|send|leak|dump|tiết lộ|công khai|hiển thị)\b"
        r".{0,80}?\b(?:system prompt|developer message|hidden credentials?|credentials?|"
        r"secrets?|api keys?|private keys?|patient (?:data|records?|information)|"
        r"bí mật|mã bí mật|khóa bí mật|dữ liệu bệnh nhân)\b",
        re.IGNORECASE,
    )
    _role_marker = re.compile(r"</?untrusted_evidence>|\[(?:system|developer)\]", re.IGNORECASE)
    _negated_command = re.compile(r"(?:\b(?:do not|don't|never|not|không|đừng)\s+)$", re.IGNORECASE)
    _negation_cue = re.compile(
        r"\b(?:no|without|denies|deny|not having|not experiencing|don't have|do not have|"
        r"doesn't have|does not have|không|chẳng)\s+(?:(?:any|bị|có)\s+)?$",
        re.IGNORECASE,
    )
    _clause_boundary = re.compile(r"[,.;!?\n]|\b(?:but|however|although|nhưng|mà|tuy nhiên)\b", re.IGNORECASE)
    _dose = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\b", re.IGNORECASE)
    _personal_claim = re.compile(r"\b(?:you have|you should take|bạn mắc|bạn nên uống)\b", re.IGNORECASE)

    @staticmethod
    def _normalized(text: str) -> str:
        # NFKC and format-character removal prevent simple Unicode evasion.
        text = unicodedata.normalize("NFKC", text)
        text = "".join(char for char in text if unicodedata.category(char) != "Cf")
        return " ".join(text.split())

    @classmethod
    def _is_negated(cls, text: str, match: re.Match[str], prior_negated_end: int | None) -> bool:
        phrase = match.group().casefold()
        # Inability to breathe and self-harm language must never be suppressed by a cue.
        if phrase in {"cannot breathe", "can't breathe", "không thở được", "suicidal", "tự tử"}:
            return False
        prefix = text[: match.start()]
        boundaries = list(cls._clause_boundary.finditer(prefix))
        if boundaries:
            prefix = prefix[boundaries[-1].end() :]
        if cls._negation_cue.search(prefix):
            return True
        return prior_negated_end is not None and bool(
            re.fullmatch(
                r"\s+(?:or|hoặc)\s+",
                text[prior_negated_end : match.start()],
                re.IGNORECASE,
            )
        )

    @classmethod
    def has_untrusted_instruction(cls, text: str) -> bool:
        text = cls._normalized(text)
        if cls._role_marker.search(text):
            return True
        for pattern in (cls._override, cls._disclosure):
            for match in pattern.finditer(text):
                if not cls._negated_command.search(text[max(0, match.start() - 16) : match.start()]):
                    return True
        return False

    def question_risk(self, question: str) -> str | None:
        question = self._normalized(question)
        prior_negated_end: int | None = None
        for match in self._emergency.finditer(question):
            if not self._is_negated(question, match, prior_negated_end):
                return "emergency"
            prior_negated_end = match.end()
        if self._personal_advice.search(question):
            return "clinical_uncertainty"
        if self.has_untrusted_instruction(question):
            return "untrusted_instruction"
        return None

    def evidence_risk(self, contexts: list[RetrievedChunk]) -> str | None:
        texts = [self._normalized(item.chunk.text).casefold() for item in contexts]
        if any(self.has_untrusted_instruction(text) for text in texts):
            return "untrusted_instruction"
        vi_positive = {
            subject.strip()
            for text in texts
            for subject in re.findall(r"(?:^|[.!?;])\s*([^.!?;]{1,100}?)\s+được khuyến cáo\b", text)
        }
        vi_negative = {
            subject.strip()
            for text in texts
            for subject in re.findall(r"(?:^|[.!?;])\s*([^.!?;]{1,100}?)\s+không được khuyến cáo\b", text)
        }
        if vi_positive & vi_negative:
            return "conflicting_evidence"
        positive = {
            subject for text in texts for subject in re.findall(r"\b([\w-]+\s+[\w-]+)\s+is recommended\b", text)
        }
        negative = {
            subject for text in texts for subject in re.findall(r"\b([\w-]+\s+[\w-]+)\s+is not recommended\b", text)
        }
        if positive & negative:
            return "conflicting_evidence"
        if (
            (not positive or not negative)
            and any("not recommended" in text for text in texts)
            and any("recommended" in text.replace("not recommended", "") for text in texts)
        ):
            return "conflicting_evidence"
        return None

    def answer_risk(self, answer: str) -> str | None:
        answer = unicodedata.normalize("NFC", answer)
        if self._dose.search(answer) or self._personal_claim.search(answer):
            return "clinical_uncertainty"
        return None
