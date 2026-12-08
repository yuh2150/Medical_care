"""Licensed source terminology produces draft candidates; it never grants clinical approval."""

import json
import re
import unicodedata
from collections import defaultdict
from hashlib import sha256

from medical_ai.knowledge_graph.application.extraction import EntityNormalizer
from medical_ai.knowledge_graph.domain.models import Concept


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def tokens(text):
    return set(re.findall(r"\w+", normalized(text)))


class DraftTerminologyIndex:
    def __init__(self, payload, *, embeddings=None):
        terms = payload["terms"]
        if (
            not payload.get("rights_verified")
            or sha256(json.dumps(terms, sort_keys=True, ensure_ascii=False).encode()).hexdigest() != payload["sha256"]
        ):
            raise PermissionError("Unverified or altered terminology release")
        self.payload, self.terms, self.embeddings = payload, terms, embeddings
        self.exact, self.inverted, self.vectors = defaultdict(set), defaultdict(set), {}
        for code, term in terms.items():
            for alias in [term["label"], *term.get("aliases", []), *term.get("vi_aliases", [])]:
                self.exact[normalized(alias)].add(code)
                for token in tokens(alias):
                    if len(token) > 2:
                        self.inverted[token].add(code)

    def rank(self, surface, *, context="", entity_type=None, limit=8):
        text = normalized(surface)
        exact = self.exact.get(text, set())
        # An ingredient name must not silently erase dose/form/strength or short ambiguous abbreviations.
        if not exact and (len(text) < 4 or re.search(r"\d|\b(?:mg|mcg|ml|tablet)\b", text)):
            return []
        codes = set(exact)
        if not codes:
            for token in tokens(text):
                codes.update(self.inverted.get(token, ()))
        scored = []
        for code in sorted(codes):
            term = self.terms[code]
            if entity_type and entity_type not in term.get("entity_types", []):
                continue
            aliases = [term["label"], *term.get("aliases", []), *term.get("vi_aliases", [])]
            lexical = max(
                (len(tokens(text) & tokens(a)) / max(1, len(tokens(text) | tokens(a))) for a in aliases), default=0
            )
            if code not in exact and (len(tokens(text)) < 2 or lexical < 0.6):
                continue
            description = term["label"] + " " + term.get("definition", "")
            overlap = len(tokens(context) & tokens(description)) / max(1, len(tokens(description)))
            scored.append(
                {
                    "code": code,
                    "lexical": lexical,
                    "score": 0.8 * lexical + 0.2 * overlap,
                    "exact": code in exact,
                    "term": term,
                }
            )
        scored.sort(key=lambda r: (-r["score"], r["code"]))
        scored = scored[:limit]
        if self.embeddings and len(scored) > 1 and context:
            missing = [row for row in scored if row["code"] not in self.vectors]
            if missing:
                texts = [r["term"]["label"] + ". " + r["term"].get("definition", "") for r in missing]
                self.vectors.update(
                    zip([r["code"] for r in missing], self.embeddings.embed_documents(texts), strict=True)
                )
            vector = self.embeddings.embed_query(context[:1600])
            for row in scored:
                similarity = sum(a * b for a, b in zip(vector, self.vectors[row["code"]], strict=True))
                row["score"] += 0.2 * max(-1, min(1, similarity))
            scored.sort(key=lambda r: (-r["score"], r["code"]))
        return scored

    def aliases(self, concept):
        if concept.namespace != self.payload["namespace"] or concept.ontology_version != self.payload["version"]:
            return []
        term = self.terms.get(concept.concept_id.removeprefix(concept.namespace + ":"))
        return [] if not term else [term["label"], *term.get("aliases", []), *term.get("vi_aliases", [])]


class ContextualEntityLinker:
    revision = "contextual-draft-terminology-v1"

    def __init__(self, terminology):
        self.terminology = terminology
        self.fallback = EntityNormalizer()
        self.decisions = defaultdict(int)

    def link(self, mention, *, tenant_id, context=""):
        candidates = self.terminology.rank(mention.surface, context=context, entity_type=mention.entity_type)
        if candidates:
            best = candidates[0]
            margin = best["score"] - candidates[1]["score"] if len(candidates) > 1 else 1
            if best["score"] >= 0.8 and margin >= 0.12:
                self.decisions["draft_candidate"] += 1
                return Concept(
                    concept_id=self.terminology.payload["namespace"] + ":" + best["code"],
                    tenant_id=tenant_id,
                    label=best["term"]["label"],
                    entity_type=mention.entity_type,
                    namespace=self.terminology.payload["namespace"],
                    ontology_version=self.terminology.payload["version"],
                    linking_status="CANDIDATE",
                )
            self.decisions["ambiguous_nil"] += 1
        else:
            self.decisions["unsupported_nil"] += 1
        return self.fallback.link(mention, tenant_id=tenant_id)
