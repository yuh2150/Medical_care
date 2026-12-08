"""Source-preserving relation research features; no clinical assertions or approvals are produced."""

import math
from itertools import product

from medical_ai.knowledge_graph.application.association_model import CUE, binary_metrics, pair_observations


def exact_threshold(rows, probabilities, *, required_precision=0.95, minimum_positives=20):
    if len(rows) != len(probabilities) or not 0.95 <= required_precision <= 1 or minimum_positives < 20:
        raise ValueError("Invalid relation development protocol/gate")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Non-finite or invalid probabilities")
    thresholds = sorted(
        {p for r, p in zip(rows, probabilities, strict=True) if r["eligible_span"]} | {math.nextafter(1.0, math.inf)}
    )
    trials = []
    for threshold in thresholds:
        predicted = [bool(r["eligible_span"] and p >= threshold) for r, p in zip(rows, probabilities, strict=True)]
        trials.append({"threshold": threshold, **binary_metrics([r["target"] for r in rows], predicted)})
    best = min(trials, key=lambda r: (-r["f1"], -r["precision"], -r["threshold"]))
    gate = [r for r in trials if r["precision"] >= required_precision and r["tp"] >= minimum_positives]
    operating = min(gate, key=lambda r: (-r["recall"], -r["precision"], -r["threshold"])) if gate else None
    return best, operating


def contextual_pairs(document, *, max_windows=3, max_characters=1600):
    if not 1 <= max_windows <= 3 or not 200 <= max_characters <= 1600:
        raise ValueError("Relation context budget invalid")
    mentions = document["mentions"]
    text = document["text"]
    for original in pair_observations(document):
        chemical = [
            m for m in mentions if m["native_type"] == "ChemicalEntity" and m["concepts"] == original["chemical"]
        ]
        disease = [
            m
            for m in mentions
            if m["native_type"] == "DiseaseOrPhenotypicFeature" and m["concepts"] == original["disease"]
        ]
        windows = []
        for a, b in product(chemical, disease):
            if not (a["end"] <= b["start"] or b["end"] <= a["start"]):
                continue
            left, right = sorted((a, b), key=lambda m: m["start"])
            if right["end"] - left["start"] > max_characters - 200:
                continue
            start = max(0, left["start"] - 200)
            end = min(len(text), right["end"] + 200, start + max_characters)
            if right["end"] > end:
                continue
            quote = text[start:end]
            if not CUE.search(quote):
                continue
            if any(text[m["start"] : m["end"]] != m["surface"] for m in (a, b)):
                raise ValueError("Published entity span changed")
            marked = quote
            for m, tag in sorted(((a, "CHEMICAL"), (b, "DISEASE")), key=lambda v: v[0]["start"], reverse=True):
                local_start, local_end = m["start"] - start, m["end"] - start
                marked = (
                    marked[:local_start]
                    + f" [{tag}] "
                    + marked[local_start:local_end]
                    + f" [/{tag}] "
                    + marked[local_end:]
                )
            window = {
                "start": start,
                "end": end,
                "quote": quote,
                "marked_text": marked,
                "cue_between_mentions": bool(CUE.search(text[left["end"] : right["start"]])),
                "distance": right["start"] - left["end"],
            }
            if not any(old["start"] == start and old["end"] == end for old in windows):
                windows.append(window)
        windows.sort(key=lambda w: (not w["cue_between_mentions"], w["distance"], w["start"], w["end"]))
        windows = windows[:max_windows]
        yield {
            **original,
            "eligible_span": bool(windows),
            "windows": windows,
            "features_text": "\n [NEXT_SOURCE_WINDOW] \n".join(w["marked_text"] for w in windows)
            if windows
            else "NO_EXPLICIT_RELATION_EVIDENCE",
            "native_labels_not_reinterpreted": True,
        }
