"""Bounded bilingual terminology expansion; lexical mappings are not medical advice."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from medical_ai.rag.application.clinical_safety import MedicalSafetyGate
from medical_ai.rag.domain.models import ProcessedQuery

# Search aliases only: no treatment, dose, causal or clinical-equivalence assertions.
TERMS = {
    "diabetes": ("condition", "endocrinology", ("diabetes", "đái tháo đường", "tiểu đường")),
    "hypertension": ("condition", "cardiology", ("hypertension", "high blood pressure", "tăng huyết áp")),
    "asthma": ("condition", "respiratory", ("asthma", "hen phế quản", "bệnh hen")),
    "tuberculosis": ("condition", "infectious_disease", ("tuberculosis", "bệnh lao", "lao phổi")),
    "melanoma": ("condition", "dermatology", ("melanoma", "u hắc tố", "ung thư hắc tố")),
    "skin_cancer": ("condition", "dermatology", ("skin cancer", "ung thư da")),
    "older_person": ("population", "geriatrics", ("older people", "older person", "người cao tuổi")),
    "fever": ("symptom", "general", ("fever", "sốt")),
    "cough": ("symptom", "respiratory", ("cough", "ho")),
    "metformin": ("drug", "endocrinology", ("metformin",)),
    "insulin": ("drug", "endocrinology", ("insulin",)),
}


@dataclass(frozen=True, slots=True)
class MedicalEntity:
    canonical: str
    kind: str
    specialty: str
    matched: str


def medical_entities(text: str) -> list[MedicalEntity]:
    text = unicodedata.normalize("NFC", text).casefold()
    return [
        MedicalEntity(canonical, kind, specialty, alias)
        for canonical, (kind, specialty, aliases) in TERMS.items()
        for alias in aliases
        if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text)
    ][:16]


class MedicalQueryProcessor:
    def __init__(self, *, maximum_characters: int = 4000):
        self.maximum = maximum_characters

    def process(self, query: str) -> ProcessedQuery:
        original = unicodedata.normalize("NFC", query).strip()
        if not original or len(original) > self.maximum:
            raise ValueError("Medical query is empty or too long")
        normalized = re.sub(r"\s+", " ", original)
        # Expansion never rewrites negation, numbers or a safety-sensitive question.
        if MedicalSafetyGate().question_risk(normalized):
            return ProcessedQuery(original, normalized, normalized, normalized)
        aliases = []
        for entity in medical_entities(normalized):
            for term in TERMS[entity.canonical][2]:
                if term.casefold() not in normalized.casefold() and term not in aliases:
                    aliases.append(term)
        expanded = normalized + (" | " + " ; ".join(aliases[:8]) if aliases else "")
        return ProcessedQuery(original, normalized, expanded, expanded, rewrite_used=bool(aliases))

    def retrieval_variants(self, query: str) -> list[str]:
        processed = self.process(query)
        return list(dict.fromkeys([processed.normalized, processed.dense_query]))[:2]
