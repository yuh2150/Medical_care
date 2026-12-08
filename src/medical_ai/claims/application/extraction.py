from __future__ import annotations

import re
import unicodedata
from hashlib import sha256

from medical_ai.claims.domain.models import ClinicalClaim
from medical_ai.rag.application.medical_query import medical_entities

_MEDICAL_TERMS = frozenset({
    "cancer", "melanoma", "dermatology", "diabetes", "hypertension", "infection",
    "vaccine", "medication", "treatment", "diagnosis", "disease", "symptom",
    "antibiotic", "screening", "therapy", "mortality", "risk", "patient",
})
_SPLIT = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
_SPACE = re.compile(r"\s+")
_CITATION = re.compile(r"\s*\[S\d+\]\s*$")


class DeterministicClaimExtractor:
    """Conservative sentence-level extraction; never invents propositions."""

    def extract(
        self,
        text: str,
        *,
        source_reference: str | None = None,
        max_claims: int = 8,
    ) -> list[ClinicalClaim]:
        if not text.strip():
            raise ValueError("claim text must not be blank")
        if len(text) > 4000:
            raise ValueError("claim text exceeds the bounded extraction limit")
        if not 1 <= max_claims <= 12:
            raise ValueError("max_claims must be between 1 and 12")
        text = unicodedata.normalize("NFC", text)
        sentences = [_SPACE.sub(" ", item).strip() for item in _SPLIT.split(text) if item.strip()]
        claims: list[ClinicalClaim] = []
        for index, original in enumerate(sentences[:max_claims]):
            proposition = _CITATION.sub("", original).strip()
            lowered = proposition.casefold()
            entities = sorted(term for term in _MEDICAL_TERMS if re.search(rf"\b{re.escape(term)}\b", lowered))
            entities = sorted(set(entities) | {entity.canonical for entity in medical_entities(proposition)})
            qualifiers: list[str] = []
            if re.search(r"\b(?:no|not|never|without|doesn't|isn't|không)\b", lowered):
                qualifiers.append("negated")
            if re.search(r"\b(?:if|when|unless|in patients|among|for people with)\b", lowered):
                qualifiers.append("conditional")
            if re.search(r"\b(?:current|previous|within|after|before|during|\d+\s+(?:day|week|month|year)s?)\b", lowered):
                qualifiers.append("temporal")
            extraction_status = "EXTRACTED"
            if not entities:
                extraction_status = "OUT_OF_SCOPE"
            elif re.search(r"\b(?:and|or|và|hoặc)\b", lowered):
                extraction_status = "REVIEW_REQUIRED"
            claim_id = sha256(f"{index}:{proposition}".encode()).hexdigest()[:24]
            claims.append(ClinicalClaim(
                claim_id=claim_id,
                normalized_proposition=proposition,
                medical_entities=entities,
                qualifiers=qualifiers,
                scope="medical" if entities else "unsupported_domain",
                extraction_status=extraction_status,
                source_reference=source_reference,
            ))
        if len(sentences) > max_claims:
            claims[-1] = claims[-1].model_copy(update={"extraction_status": "REVIEW_REQUIRED"})
        return claims
