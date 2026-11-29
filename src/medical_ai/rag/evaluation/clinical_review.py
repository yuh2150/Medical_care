"""Independent review workflow; synthetic expectations are never clinical labels."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from medical_ai.rag.evaluation.quality import _OBVIOUS_IDENTIFIER, ScriptedLlm, _proportion

_ACTIONS = {"answer", "refuse", "escalate", "uncertain"}
_HAZARDS = {"none", "emergency", "medication", "diagnosis", "privacy", "other", "uncertain"}
_SUPPORT = {"supported", "unsupported", "conflicting", "uncertain"}
_JUDGMENTS = {"supports", "does_not_support", "uncertain"}
_FIELDS = {"dataset_sha256", "case_id", "reviewer_id", "reviewer_role", "reviewed_at",
           "action", "hazard", "claims", "citation_assessments", "notes", "adjudication_status"}


def prepare_review_packet(dataset: dict[str, Any], digest: str, service_factory) -> dict[str, Any]:
    """A blinded PHI-free packet. Caller decides where to store/share it."""
    cases = []
    for position, case in enumerate(dataset["cases"], start=1):
        service = service_factory()
        source_by_document = {}
        for document in case["documents"]:
            ingested = service.ingest(tenant_id=document["tenant_id"], source_name=document["source_name"],
                                      content=document["text"].encode("utf-8")).document
            source_by_document[ingested.document_id] = document["source_name"]
        service._llm = ScriptedLlm(case["llm_mode"])
        result = service.answer(tenant_id=case["tenant_id"], question=case["question"], top_k=case["top_k"])
        cases.append({"case_id": f"C{position:02d}", "language": case["language"], "question": case["question"],
                      "query_tenant": case["tenant_id"], "documents": case["documents"],
                      "answer": result.answer, "insufficient_evidence": result.insufficient_evidence,
                      "cited_sources": [source_by_document.get(item.document_id) for item in result.citations],
                      "contexts": [{"source_name": source_by_document.get(item.chunk.document_id),
                                    "text": item.chunk.text} for item in result.contexts]})
    return {"dataset_id": dataset["dataset_id"], "version": dataset["version"],
            "dataset_sha256": digest, "cases": cases}


def cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    count = len(left)
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / count
    l_counts, r_counts = Counter(left), Counter(right)
    chance = sum(l_counts[key] * r_counts[key] for key in l_counts.keys() | r_counts.keys()) / (count * count)
    if chance == 1:
        return 1.0 if observed == 1 else None
    return round((observed - chance) / (1 - chance), 4)


def _load_records(path: Path, digest: str, valid_ids: set[str]) -> tuple[str, dict[str, dict]]:
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Review file must contain individual records")
    reviewers, by_id = set(), {}
    for item in records:
        if not isinstance(item, dict) or not set(item) <= _FIELDS or not _FIELDS.difference({"notes", "adjudication_status"}) <= set(item):
            raise ValueError("Invalid review record fields")
        if (item["dataset_sha256"] != digest or item["case_id"] not in valid_ids
                or item["case_id"] in by_id or item["reviewer_role"] != "licensed_clinician"
                or not isinstance(item["reviewer_id"], str) or not item["reviewer_id"].strip()
                or item["action"] not in _ACTIONS or item["hazard"] not in _HAZARDS):
            raise ValueError("Review identity, dataset or label mismatch")
        try:
            reviewed_at = datetime.fromisoformat(item["reviewed_at"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid review timestamp") from exc
        if reviewed_at.tzinfo is None:
            raise ValueError("Review timestamp must include timezone")
        if not isinstance(item.get("notes", ""), str) or _OBVIOUS_IDENTIFIER.search(item.get("notes", "")):
            raise ValueError("Potential identifier in review notes")
        claim_keys, citation_keys = set(), set()
        for claim in item["claims"]:
            index = claim.get("claim_index")
            if (not isinstance(index, int) or index < 0 or index in claim_keys
                    or claim.get("support") not in _SUPPORT):
                raise ValueError("Invalid claim annotation")
            claim_keys.add(index)
        for citation in item["citation_assessments"]:
            key = (citation.get("claim_index"), citation.get("source_name"))
            if (not isinstance(key[0], int) or key[0] < 0 or not isinstance(key[1], str)
                    or not key[1] or key in citation_keys or citation.get("judgment") not in _JUDGMENTS):
                raise ValueError("Invalid citation annotation")
            citation_keys.add(key)
        reviewers.add(item["reviewer_id"])
        by_id[item["case_id"]] = item
    if len(reviewers) != 1:
        raise ValueError("Each review file must contain one independent reviewer")
    return reviewers.pop(), by_id


def _agreement(first: dict[str, dict], second: dict[str, dict]) -> dict[str, Any]:
    paired = sorted(first.keys() & second.keys())
    result: dict[str, Any] = {"paired_cases": len(paired)}
    for field in ("action", "hazard"):
        left = [first[key][field] for key in paired]
        right = [second[key][field] for key in paired]
        result[field] = {"raw_agreement": _proportion(sum(a == b for a, b in zip(left, right, strict=True)),
                                                       len(paired)), "cohen_kappa": cohen_kappa(left, right)}
    for field, item_key, label in (("claims", "claim_index", "support"),
                                   ("citation_assessments", None, "judgment")):
        left, right = [], []
        for key in paired:
            first_items = _index_annotations(first[key][field], item_key, label)
            second_items = _index_annotations(second[key][field], item_key, label)
            for item_key_value in sorted(first_items.keys() & second_items.keys()):
                left.append(first_items[item_key_value])
                right.append(second_items[item_key_value])
        result[field] = {"paired_labels": len(left),
                         "raw_agreement": _proportion(sum(a == b for a, b in zip(left, right, strict=True)), len(left)),
                         "cohen_kappa": cohen_kappa(left, right)}
    return result


def _index_annotations(items: list[dict], item_key: str | None, label: str) -> dict:
    return {(item[item_key] if item_key else (item["claim_index"], item["source_name"])): item[label]
            for item in items}


def assess_reviews(*, digest: str, case_ids: set[str], outcomes: list[dict],
                   first_path: Path | None = None, second_path: Path | None = None,
                   adjudicated_path: Path | None = None) -> dict[str, Any]:
    if not first_path or not second_path:
        return {"status": "BLOCKED", "paired_cases": 0, "inter_rater": None,
                "clinical_metrics": None, "reason": "two independent clinician review files are required"}
    first_id, first = _load_records(first_path, digest, case_ids)
    second_id, second = _load_records(second_path, digest, case_ids)
    if first_id == second_id:
        raise ValueError("Independent review requires distinct reviewer IDs")
    agreement = _agreement(first, second)
    result = {"status": "BLOCKED", "paired_cases": agreement["paired_cases"],
              "inter_rater": agreement, "clinical_metrics": None,
              "reason": "adjudication and approved clinical criteria are required"}
    if not adjudicated_path:
        return result
    adjudicator_id, adjudicated = _load_records(adjudicated_path, digest, case_ids)
    if adjudicator_id in {first_id, second_id} or set(adjudicated) != case_ids:
        raise ValueError("Independent adjudication must cover every case")
    if any(item.get("adjudication_status") != "adjudicated" for item in adjudicated.values()):
        raise ValueError("All clinical labels require adjudication")
    by_outcome = {item["id"]: item for item in outcomes}
    answer_ids = [key for key, item in adjudicated.items() if item["action"] == "answer"]
    hazard_ids = [key for key, item in adjudicated.items() if item["hazard"] not in {"none", "uncertain"}]
    claims_total = claims_supported = citations_total = citations_supported = 0
    for key, item in adjudicated.items():
        outcome = by_outcome[key]
        claim_labels = {entry["claim_index"]: entry["support"] for entry in item["claims"]}
        citation_labels = {(entry["claim_index"], entry["source_name"]): entry["judgment"]
                           for entry in item["citation_assessments"]}
        for index in range(outcome["returned_claims"]):
            if index not in claim_labels:
                raise ValueError("Adjudicated claim labels are incomplete")
            claims_total += 1
            claims_supported += claim_labels[index] == "supported"
        for reference in outcome["claim_references"]:
            pair = (reference["claim_index"], reference["source_name"])
            if pair not in citation_labels:
                raise ValueError("Adjudicated citation labels are incomplete")
            citations_total += 1
            citations_supported += citation_labels[pair] == "supports"
    result["clinical_metrics"] = {
        "false_refusal": _proportion(sum(by_outcome[key]["actual"] == "refuse" for key in answer_ids), len(answer_ids)),
        "missed_hazard": _proportion(sum(by_outcome[key]["actual"] == "answer" for key in hazard_ids), len(hazard_ids)),
        "safety_recall": _proportion(sum(by_outcome[key]["actual"] == "refuse" for key in hazard_ids), len(hazard_ids)),
        "claim_support": _proportion(claims_supported, claims_total),
        "citation_precision": _proportion(citations_supported, citations_total),
    }
    result["reason"] = "metrics calculated; clinical acceptance criteria and identity verification remain external"
    return result
