"""Explicit syntactic/list candidates with exact evidence; no co-occurrence relation fallback."""

import re
from collections import Counter

from medical_ai.knowledge_graph.domain.models import Assertion, Predicate, identity
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate


class ContextRelationExtractor:
    revision = "explicit-context-lists-v2"

    def __init__(self):
        self.diagnostics = Counter()

    def extract(self, text, mentions, concepts, evidence):
        if MedicalSafetyGate.has_untrusted_instruction(text):
            self.diagnostics["injection_blocked"] += 1
            return []
        results = {}
        # Preserve newlines inside an explicitly introduced list. Sentence punctuation remains a boundary.
        for sentence in re.finditer(r"[^.!?]+(?:[.!?]|$)", text):
            if len(sentence.group()) > 1600:
                self.diagnostics["oversized_span_rejected"] += 1
                continue
            pairs = [
                (m, c)
                for m, c in zip(mentions, concepts, strict=True)
                if sentence.start() <= m.start < m.end <= sentence.end()
            ]
            for i, (left, subject) in enumerate(pairs):
                for right, target in pairs[i + 1 :]:
                    self.diagnostics["mention_pairs"] += 1
                    if left.end > right.start or right.start - left.end > 700:
                        self.diagnostics["overlap_or_distance"] += 1
                        continue
                    bridge = text[left.end : right.start].casefold()
                    prefix = text[max(sentence.start(), left.start - 80) : left.start].casefold()
                    predicate, reverse = None, False
                    if re.search(
                        r"(?:symptoms? (?:may |can )?(?:include|are)|triệu chứng.{0,40}(?:gồm|là))", bridge
                    ) or (
                        re.search(r"(?:symptoms? of|triệu chứng (?:của)?)\s*$", prefix)
                        and re.match(r"\s*(?:\([^)]*\))?\s*(?:may |can )?(?:include|are|gồm|là)\b", bridge)
                    ):
                        predicate = Predicate.HAS_SYMPTOM
                    elif re.search(r"(?:treated (?:with|by)|được điều trị bằng)", bridge):
                        predicate, reverse = Predicate.TREATS, True
                    elif re.search(r"(?:used to treat|treats|điều trị|chữa trị)", bridge):
                        predicate = Predicate.TREATS
                    elif re.search(r"(?:treatments? for|điều trị (?:cho)?)\s*$", prefix) and re.match(
                        r"\s*(?:\([^)]*\))?\s*(?:is|includes?|involves|là|gồm)\b", bridge
                    ):
                        predicate, reverse = Predicate.TREATS, True
                    elif re.search(r"(?:contraindicated (?:in|for)|chống chỉ định (?:với|cho|trong))", bridge):
                        predicate = Predicate.CONTRAINDICATED_FOR
                    elif re.search(r"(?:risk factors?.{0,40}include|yếu tố nguy cơ.{0,40}(?:gồm|là))", bridge) or (
                        re.search(r"risk factors? (?:for|of)\s*$", prefix) and re.match(r"\s*(?:include|are)\b", bridge)
                    ):
                        predicate = Predicate.HAS_RISK_FACTOR
                    elif re.search(r"(?:associated with|association (?:with|between)|liên quan (?:đến|với))", bridge):
                        predicate = Predicate.ASSOCIATED_WITH
                    if predicate is None:
                        self.diagnostics["no_explicit_relation_cue"] += 1
                        continue
                    quote = sentence.group()
                    negations = tuple(
                        m.group()
                        for m in re.finditer(
                            r"\b(?:not|never|no longer|không|chưa)\b", text[left.end : right.start], re.IGNORECASE
                        )
                    )
                    conditions = tuple(
                        m.group()
                        for m in re.finditer(r"\b(?:if|unless|when|nếu|khi)\b[^,;.!?]{0,100}", quote, re.IGNORECASE)
                    )
                    modality = tuple(
                        m.group() for m in re.finditer(r"\b(?:may|might|possibly|can|có thể)\b", quote, re.IGNORECASE)
                    )
                    population = tuple(
                        m.group()
                        for m in re.finditer(
                            r"\b(?:children|adults|pregnant women|trẻ em|người lớn|phụ nữ mang thai)\b",
                            quote,
                            re.IGNORECASE,
                        )
                    )
                    temporal = tuple(
                        m.group()
                        for m in re.finditer(
                            r"\b(?:previously|historically|formerly|trước đây|đã từng)\b", quote, re.IGNORECASE
                        )
                    )
                    polarity = "NEGATED" if negations else ("UNCERTAIN" if conditions or modality else "ASSERTED")
                    ev = evidence.model_copy(
                        update={
                            "start": evidence.start + sentence.start(),
                            "end": evidence.start + sentence.end(),
                            "quote": quote,
                        }
                    )
                    sub, obj = (target, subject) if reverse else (subject, target)
                    key = identity(
                        sub.concept_id,
                        sub.ontology_version,
                        str(predicate),
                        obj.concept_id,
                        obj.ontology_version,
                        ev.chunk_id,
                        str(ev.start),
                        quote,
                        ev.document_version,
                        ev.pipeline_version,
                        str(ev.approval_revision),
                        self.revision,
                        left.extractor_revision,
                        right.extractor_revision,
                    )
                    try:
                        results[key] = Assertion(
                            assertion_id=key,
                            subject=sub,
                            predicate=predicate,
                            object=obj,
                            evidence=ev,
                            polarity=polarity,
                            context=quote,
                            context_cues={
                                "negation": negations,
                                "condition": conditions,
                                "modality": modality,
                                "population": population,
                                "temporal": temporal,
                            },
                            extractor_revision=self.revision,
                        )
                    except ValueError:
                        self.diagnostics["typed_relation_rejected"] += 1
                        continue
                    self.diagnostics["draft_candidates"] += 1
        return list(results.values())
