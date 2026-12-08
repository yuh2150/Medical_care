"""Local span NER and conservative explicit relation candidates, never approvals."""

import re
import unicodedata

from medical_ai.knowledge_graph.domain.models import (
    Assertion,
    Concept,
    EntityType,
    Evidence,
    Mention,
    Predicate,
    identity,
)
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate
from medical_ai.rag.application.medical_query import medical_entities

LABELS = {
    "disease": EntityType.DISEASE,
    "symptom": EntityType.SYMPTOM,
    "drug": EntityType.DRUG,
    "treatment": EntityType.TREATMENT,
    "risk factor": EntityType.RISK_FACTOR,
    "anatomy": EntityType.ANATOMY,
    "medical procedure": EntityType.PROCEDURE,
}


class GlinerMedicalNer:
    def __init__(self, model_path, *, revision, threshold=0.5, device="cpu"):
        self.model_path, self.revision, self.threshold, self.device = (
            model_path,
            revision + ":window320-v1",
            threshold,
            device,
        )
        self._model = None

    def extract(self, text):
        if self._model is None:
            from gliner import GLiNER

            self._model = GLiNER.from_pretrained(self.model_path, local_files_only=True).to(self.device)
            self._model.eval()
        if MedicalSafetyGate.has_untrusted_instruction(text):
            return []
        values = []
        position = 0
        while position < len(text):
            end = min(len(text), position + 320)
            if end < len(text):
                boundary = text.rfind(" ", position + 240, end)
                if boundary > position:
                    end = boundary
            window = text[position:end]
            for row in self._model.predict_entities(window, list(LABELS), threshold=self.threshold, flat_ner=False):
                values.append({**row, "start": row["start"] + position, "end": row["end"] + position})
            if end == len(text):
                break
            position = max(position + 1, end - 80)
            while position < end and not text[position - 1].isspace():
                position += 1
        mentions = {}
        for row in values:
            start, end = row["start"], row["end"]
            if row["label"] in LABELS and 0 <= start < end <= len(text) and text[start:end] == row["text"]:
                mention = Mention(
                    surface=text[start:end],
                    start=start,
                    end=end,
                    confidence=row["score"],
                    entity_type=LABELS[row["label"]],
                    extractor_revision=self.revision,
                )
                key = (start, end, mention.entity_type)
                if key not in mentions or mentions[key].confidence < mention.confidence:
                    mentions[key] = mention
        return sorted(mentions.values(), key=lambda m: (m.start, m.end, m.entity_type))


class EntityNormalizer:
    """Local identity is deterministic, but not a clinically reviewed ontology link."""

    revision = "local-normalizer-v2-exact-alias"

    def __init__(self, registry=None):
        self.registry = registry

    def link(self, mention: Mention, *, tenant_id, context=""):
        label = " ".join(unicodedata.normalize("NFC", mention.surface).casefold().split())
        if self.registry:
            candidates = []
            for namespace, entry in self.registry.entries.items():
                for code in entry.get("terms", {}):
                    term = self.registry.resolve(namespace=namespace, version=entry.get("version"), code=code)
                    if (
                        term
                        and term.get("entity_type") == mention.entity_type
                        and label
                        in {
                            " ".join(unicodedata.normalize("NFC", a).casefold().split())
                            for a in [term.get("label", ""), *term.get("aliases", [])]
                        }
                    ):
                        candidates.append((namespace, entry["version"], code, term))
            if len(candidates) == 1:
                namespace, version, code, term = candidates[0]
                return Concept(
                    concept_id=namespace + ":" + code,
                    tenant_id=tenant_id,
                    label=term["label"],
                    entity_type=mention.entity_type,
                    namespace=namespace,
                    ontology_version=version,
                    linking_status="VERIFIED",
                )
        aliases = medical_entities(label)
        compatible = {EntityType.DISEASE: "condition", EntityType.SYMPTOM: "symptom", EntityType.DRUG: "drug"}
        matches = {
            m.canonical
            for m in aliases
            if m.kind == compatible.get(mention.entity_type) and " ".join(m.matched.casefold().split()) == label
        }
        if len(matches) == 1:
            label = next(iter(matches))
        return Concept(
            concept_id="LOCAL:" + identity(tenant_id, mention.entity_type, label, self.revision),
            tenant_id=tenant_id,
            label=label,
            entity_type=mention.entity_type,
            ontology_version=self.revision,
        )


class OntologyRegistry:
    def __init__(self, entries=()):
        self.entries = {entry["namespace"]: dict(entry) for entry in entries}

    def validates(self, concept):
        if concept.namespace == "LOCAL" or concept.linking_status != "VERIFIED":
            return False
        term = self.resolve(
            namespace=concept.namespace,
            version=concept.ontology_version,
            code=concept.concept_id.removeprefix(concept.namespace + ":"),
        )
        return bool(term and term.get("entity_type") == concept.entity_type and term.get("label") == concept.label)

    def resolve(self, *, namespace, version, code):
        entry = self.entries.get(namespace)
        if (
            not entry
            or not entry.get("rights_verified")
            or not entry.get("aliases_reviewed")
            or entry.get("version") != version
            or not entry.get("sha256")
            or not entry.get("license_id")
            or code not in entry.get("terms", {})
        ):
            return None
        import json
        from hashlib import sha256

        if (
            sha256(json.dumps(entry["terms"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            != entry["sha256"]
        ):
            return None
        term = entry["terms"][code]
        return None if term.get("deprecated") else term


class ExplicitRelationExtractor:
    revision = "explicit-bilingual-spans-v1"

    def extract(self, text, mentions, concepts, evidence: Evidence):
        if MedicalSafetyGate.has_untrusted_instruction(text):
            return []
        results = {}
        for sentence in re.finditer(r"[^.!?\n]+(?:[.!?]|$)", text):
            sentence_mentions = [
                (m, c)
                for m, c in zip(mentions, concepts, strict=True)
                if sentence.start() <= m.start < m.end <= sentence.end()
            ]
            for i, (left, subject) in enumerate(sentence_mentions):
                for right, target in sentence_mentions[i + 1 :]:
                    if left.end > right.start or right.start - left.end > 200:
                        continue
                    between = text[left.end : right.start].casefold()
                    predicate, reverse = None, False
                    if re.search(r"(?:symptoms? (?:include|are)|triệu chứng.{0,30}(?:gồm|là))", between):
                        predicate = Predicate.HAS_SYMPTOM
                    elif re.search(r"(?:used to treat|treats|điều trị|chữa trị)", between):
                        predicate = Predicate.TREATS
                        reverse = bool(re.search(r"(?:treated with|được điều trị bằng)", between))
                    elif re.search(r"(?:contraindicated (?:in|for)|chống chỉ định (?:với|cho|trong))", between):
                        predicate = Predicate.CONTRAINDICATED_FOR
                    elif re.search(r"(?:risk factors?.{0,30}include|yếu tố nguy cơ.{0,30}(?:gồm|là))", between):
                        predicate = Predicate.HAS_RISK_FACTOR
                    elif re.search(r"(?:associated with|association (?:with|between)|liên quan (?:đến|với))", between):
                        predicate = Predicate.ASSOCIATED_WITH
                    if predicate is None:
                        continue
                    sub, obj = (target, subject) if reverse else (subject, target)
                    quote = sentence.group()
                    polarity = (
                        "NEGATED"
                        if re.search(r"\b(?:not|never|không)\b", quote, re.IGNORECASE)
                        else (
                            "UNCERTAIN"
                            if re.search(r"\b(?:may|might|possibly|có thể|nếu|if)\b", quote, re.IGNORECASE)
                            else "ASSERTED"
                        )
                    )
                    span = evidence.model_copy(
                        update={
                            "start": evidence.start + sentence.start(),
                            "end": evidence.start + sentence.end(),
                            "quote": quote,
                        }
                    )
                    key = identity(
                        sub.concept_id,
                        predicate,
                        obj.concept_id,
                        span.chunk_id,
                        str(span.start),
                        quote,
                        self.revision,
                        span.document_version,
                        str(span.approval_revision),
                        span.pipeline_version,
                        left.extractor_revision,
                        right.extractor_revision,
                    )
                    try:
                        results[key] = Assertion(
                            assertion_id=key,
                            subject=sub,
                            predicate=predicate,
                            object=obj,
                            evidence=span,
                            context=quote,
                            polarity=polarity,
                            extractor_revision=self.revision,
                        )
                    except ValueError:
                        continue  # A phrase cannot override the typed relation schema.
        return list(results.values())
