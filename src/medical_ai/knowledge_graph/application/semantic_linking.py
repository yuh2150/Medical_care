"""Dense/lexical source terminology retrieval with development-calibrated abstention. Draft links only."""

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np

from medical_ai.knowledge_graph.application.extraction import EntityNormalizer
from medical_ai.knowledge_graph.application.terminology import DraftTerminologyIndex, normalized, tokens
from medical_ai.knowledge_graph.domain.models import Concept


class SemanticTermIndex:
    def __init__(self, root, payload, embeddings):
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        if self.manifest["terms_sha256"] != payload["sha256"]:
            raise ValueError("Dense terminology index has a different source release")
        if sha256((root / "vectors.npy").read_bytes()).hexdigest() != self.manifest["vectors_sha256"]:
            raise ValueError("Dense terminology vectors changed")
        self.codes = self.manifest["codes"]
        self.vectors = np.load(root / "vectors.npy", allow_pickle=False, mmap_mode="r")
        if self.vectors.ndim != 2 or len(self.vectors) != len(self.codes):
            raise ValueError("Invalid terminology vector shape")
        self.terms, self.embeddings = payload["terms"], embeddings
        self.positions = {code: index for index, code in enumerate(self.codes)}
        self.type_masks = {}
        self.query_vectors = {}

    def vector(self, text):
        key = normalized(text)
        if key not in self.query_vectors:
            if len(self.query_vectors) >= 10000:
                self.query_vectors.clear()
            self.query_vectors[key] = np.asarray(self.embeddings.embed_query(text), dtype=np.float32)
        return self.query_vectors[key]

    def search(self, surface, *, entity_type, limit=64):
        scores = self.vectors @ self.vector(surface)
        if entity_type not in self.type_masks:
            self.type_masks[entity_type] = np.asarray(
                [entity_type in self.terms[code].get("entity_types", []) for code in self.codes]
            )
        allowed = self.type_masks[entity_type]
        indices = np.flatnonzero(allowed)
        if not len(indices):
            return []
        selected = indices[np.argsort(-scores[indices], kind="stable")[:limit]]
        return [{"code": self.codes[index], "dense": float(scores[index])} for index in selected]


class SemanticContextualLinker:
    revision = "semantic-source-meSH-context-v2"

    def __init__(self, payload, semantic, *, policy=None):
        self.terminology = DraftTerminologyIndex(payload)
        self.semantic = semantic
        self.policy = policy or {"minimum_score": 0.82, "minimum_margin": 0.05}
        self.fallback = EntityNormalizer()
        self.alias_tokens = {
            code: [tokens(alias) for alias in [term["label"], *term.get("aliases", []), *term.get("vi_aliases", [])]]
            for code, term in self.terminology.terms.items()
        }
        self.reranker = None
        self.calibrator = None

    def expanded_surface(self, surface, context):
        if len(surface) > 12 or not context:
            return surface, False
        matches = re.finditer(r"([^().;:]{3,150})\(\s*" + re.escape(surface) + r"\s*\)", context, re.IGNORECASE)
        expansions = set()
        for match in matches:
            local_expansions = []
            words = match.group(1).strip().split()
            for length in range(1, min(len(words), 12) + 1):
                candidate = " ".join(words[-length:])
                if normalized(candidate) in self.terminology.exact:
                    local_expansions.append(candidate)
            if local_expansions:
                expansions.add(max(local_expansions, key=len))
        return (max(expansions, key=len), True) if len(expansions) == 1 else (surface, False)

    def rank(self, mention, *, context):
        surface, expanded = self.expanded_surface(mention.surface, context)
        # Preserve dose/form/strength; no semantic ingredient collapse for medication strings.
        if (
            mention.entity_type == "Drug"
            and re.search(r"\d|\b(?:mg|mcg|ml|tablet)\b", surface)
            and normalized(surface) not in self.terminology.exact
        ):
            return []
        if len(surface) < 4 and not expanded and normalized(surface) not in self.terminology.exact:
            return []
        rows = self.semantic.search(surface, entity_type=mention.entity_type)
        scores = {row["code"]: row["dense"] for row in rows}
        exact = self.terminology.exact.get(normalized(surface), set())
        lexical_codes = set(exact)
        for token in tokens(surface):
            lexical_codes.update(self.terminology.inverted.get(token, ()))
        surface_tokens = tokens(surface)
        lexical_scores = {
            code: max(
                len(surface_tokens & alias) / max(1, len(surface_tokens | alias)) for alias in self.alias_tokens[code]
            )
            for code in lexical_codes
            if mention.entity_type in self.terminology.terms[code].get("entity_types", [])
        }
        codes = set(scores) | exact | set(sorted(lexical_scores, key=lambda code: (-lexical_scores[code], code))[:64])
        # Local mention context, rather than the first 1,600 characters of an abstract.
        local = context[max(0, mention.start - 256) : min(len(context), mention.end + 256)]
        context_vector = self.semantic.vector(local or surface)
        lookup = self.semantic.positions
        candidates = []
        for code in codes:
            term = self.terminology.terms[code]
            if mention.entity_type not in term.get("entity_types", []):
                continue
            lexical = lexical_scores.get(code)
            if lexical is None:
                lexical = max(
                    len(surface_tokens & alias) / max(1, len(surface_tokens | alias))
                    for alias in self.alias_tokens[code]
                )
            position = lookup.get(code)
            dense = scores.get(
                code,
                float(self.semantic.vectors[position] @ self.semantic.vector(surface)) if position is not None else 0,
            )
            contextual = float(self.semantic.vectors[position] @ context_vector) if position is not None else 0
            score = 0.35 * lexical + 0.5 * dense + 0.15 * contextual + (0.18 if code in exact else 0)
            candidates.append(
                {
                    "code": code,
                    "score": score,
                    "lexical": lexical,
                    "dense": dense,
                    "contextual": contextual,
                    "exact": code in exact,
                    "source_expansion": expanded,
                }
            )
        if self.reranker is not None and candidates:
            for row, score in zip(
                candidates, self.reranker.predict_proba([self.features(c) for c in candidates])[:, 1], strict=True
            ):
                row["score"] = float(score)
        return sorted(candidates, key=lambda row: (-row["score"], row["code"]))[:64]

    @staticmethod
    def features(row):
        return [row["lexical"], row["dense"], row["contextual"], float(row["exact"]), float(row["source_expansion"])]

    def decide(self, candidates):
        if not candidates:
            return None
        margin = candidates[0]["score"] - candidates[1]["score"] if len(candidates) > 1 else 1
        score = (
            float(self.calibrator.predict([candidates[0]["score"]])[0])
            if self.calibrator is not None
            else candidates[0]["score"]
        )
        return (
            candidates[0] if score >= self.policy["minimum_score"] and margin >= self.policy["minimum_margin"] else None
        )

    def link(self, mention, *, tenant_id, context=""):
        best = self.decide(self.rank(mention, context=context))
        if best:
            term = self.terminology.terms[best["code"]]
            return Concept(
                concept_id=self.terminology.payload["namespace"] + ":" + best["code"],
                tenant_id=tenant_id,
                label=term["label"],
                entity_type=mention.entity_type,
                namespace=self.terminology.payload["namespace"],
                ontology_version=self.terminology.payload["version"],
                linking_status="CANDIDATE",
            )
        return self.fallback.link(mention, tenant_id=tenant_id)


class LinearCandidateRanker:
    def __init__(self, payload):
        self.coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
        self.intercept = float(payload["intercept"])
        if (
            self.coefficients.shape != (5,)
            or not np.isfinite(self.coefficients).all()
            or not np.isfinite(self.intercept)
        ):
            raise ValueError("Invalid candidate model coefficients")

    def predict_proba(self, rows):
        scores = np.asarray(rows, dtype=np.float64) @ self.coefficients + self.intercept
        probabilities = 1 / (1 + np.exp(-np.clip(scores, -40, 40)))
        return np.column_stack((1 - probabilities, probabilities))


class PiecewiseLinkCalibrator:
    def __init__(self, payload):
        self.x = np.asarray(payload["x"], dtype=np.float64)
        self.y = np.asarray(payload["y"], dtype=np.float64)
        if (
            len(self.x) < 2
            or self.x.shape != self.y.shape
            or not np.isfinite(self.x).all()
            or not np.isfinite(self.y).all()
            or not np.all(np.diff(self.x) > 0)
            or not np.all(np.diff(self.y) >= 0)
            or np.any((self.y < 0) | (self.y > 1))
        ):
            raise ValueError("Invalid link calibration curve")

    def predict(self, rows):
        return np.interp(rows, self.x, self.y)


def load_semantic_linker(report_path, embeddings):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for name, digest in report["files"].items():
        path = (report_path.parent / name).resolve()
        if path.parent != report_path.parent.resolve() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Semantic linking policy artifacts changed")
    payload = json.loads(Path("artifacts/ontology/mesh2026/draft-registry.json").read_text(encoding="utf-8"))
    if report["terms_sha256"] != payload["sha256"]:
        raise ValueError("Semantic policy source version changed")
    semantic = SemanticTermIndex("artifacts/ontology/mesh2026/semantic-bge-m3-v2", payload, embeddings)
    linker = SemanticContextualLinker(payload, semantic, policy=report["policy"])
    linker.reranker = LinearCandidateRanker(json.loads((report_path.parent / "candidate-reranker.json").read_text()))
    linker.calibrator = PiecewiseLinkCalibrator(json.loads((report_path.parent / "nil-calibrator.json").read_text()))
    return linker
