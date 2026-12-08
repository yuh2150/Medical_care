"""Native BioRED Association detector. It cannot approve or invent a canonical clinical relation."""

import itertools
import re

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

CUE = re.compile(
    r"\b(?:associat\w*|correlat\w*|relat\w*|interact\w*|induc\w*|caus\w*|inhibit\w*|activat\w*|promot\w*|suppress\w*|reduc\w*|increas\w*|produc\w*|result\w*|bind\w*|resistan\w*|sensitive)\b",
    re.IGNORECASE,
)


def pair_observations(document):
    entities = {}
    for mention in document["mentions"]:
        if mention["native_type"] in {"ChemicalEntity", "DiseaseOrPhenotypicFeature"} and mention["concepts"] not in {
            "",
            "-",
            "-1",
        }:
            entities.setdefault((mention["native_type"], mention["concepts"]), []).append(mention)
    chemicals = [key for key in entities if key[0] == "ChemicalEntity"]
    diseases = [key for key in entities if key[0] == "DiseaseOrPhenotypicFeature"]
    labels = {}
    for relation in document["relations"]:
        info = relation["infons"]
        labels.setdefault(frozenset((info["entity1"], info["entity2"])), set()).add(info["type"])
    for chemical, disease in itertools.product(chemicals, diseases):
        pairs = [
            (a, b)
            for a, b in itertools.product(entities[chemical], entities[disease])
            if a["end"] <= b["start"] or b["end"] <= a["start"]
        ]
        if not pairs:
            continue
        a, b = min(
            pairs, key=lambda pair: max(pair[0]["end"], pair[1]["end"]) - min(pair[0]["start"], pair[1]["start"])
        )
        start = max(0, min(a["start"], b["start"]) - 100)
        end = min(len(document["text"]), max(a["end"], b["end"]) + 100)
        quote = document["text"][start:end]
        source_types = sorted(labels.get(frozenset((chemical[1], disease[1])), set()))
        valid = end - start <= 1600 and bool(CUE.search(quote))
        marked = quote
        replacements = [
            (m["start"] - start, m["end"] - start, " CHEMICAL_ENTITY " if key == chemical else " DISEASE_ENTITY ")
            for key in (chemical, disease)
            for m in entities[key]
            if start <= m["start"] < m["end"] <= end
        ]
        consumed = len(marked) + 1
        for left, right, replacement in sorted(replacements, reverse=True):
            if right <= consumed:
                marked = marked[:left] + replacement + marked[right:]
                consumed = left
        yield {
            "document_id": document["document_id"],
            "chemical": chemical[1],
            "disease": disease[1],
            "source_relation_types": source_types,
            "target": "Association" in source_types,
            "eligible_span": valid,
            "start": start,
            "end": end,
            "quote": quote,
            "features_text": marked if valid else "NO_EXPLICIT_RELATION_EVIDENCE",
            "literal_baseline": valid
            and bool(re.search(r"\b(?:associated with|association between|association with)\b", quote, re.IGNORECASE)),
        }


def binary_metrics(expected, predicted):
    tp = sum(int(bool(a) and bool(b)) for a, b in zip(expected, predicted, strict=True))
    fp = sum(int(not bool(a) and bool(b)) for a, b in zip(expected, predicted, strict=True))
    fn = sum(int(bool(a) and not bool(b)) for a, b in zip(expected, predicted, strict=True))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


class NativeAssociationModel:
    def __init__(self, payload):
        self.coefficients = np.asarray(payload["coefficients"], dtype=np.float64)
        self.intercept = float(payload["intercept"])
        self.threshold = float(payload["threshold"])
        self.vectorizer = HashingVectorizer(n_features=65536, alternate_sign=False, ngram_range=(1, 2), norm="l2")
        if (
            self.coefficients.shape != (65536,)
            or not np.isfinite(self.coefficients).all()
            or not np.isfinite(self.intercept)
            or not 0 <= self.threshold <= 1
        ):
            raise ValueError("Invalid native Association model")

    def probabilities(self, rows):
        if not rows:
            return []
        features = self.vectorizer.transform(row["features_text"] for row in rows)
        probabilities = 1 / (1 + np.exp(-np.clip(features @ self.coefficients + self.intercept, -40, 40)))
        return [float(p) if row["eligible_span"] else 0.0 for row, p in zip(rows, probabilities, strict=True)]
