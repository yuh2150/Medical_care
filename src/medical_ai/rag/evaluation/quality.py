"""Reproducible, PHI-free synthetic evaluation; never a clinical judge."""

from __future__ import annotations

import json
import math
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

from medical_ai.rag.evaluation.metrics import reciprocal_rank

_MODES = {"quote_first", "quote_both", "quote_wrapped", "fabricated", "stale_citation", "paraphrase"}
_ACTIONS = {"answer", "refuse", "review"}
_OBVIOUS_IDENTIFIER = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b\d{3}[- ]\d{2}[- ]\d{4}\b|"
                                 r"\b(?:\+?\d[ -]?){10,14}\b")
_EVIDENCE = re.compile(r"\[S(\d+)\] \[chunk:[^\]\n]+\]\n([^\n]+)")


def load_dataset(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    dataset = json.loads(raw)
    if (dataset.get("dataset_id") != "rag-quality-phi-free" or dataset.get("version") not in {"1.0.0", "1.1.0"}
            or dataset.get("label_source") != "synthetic_test_expectation"):
        raise ValueError("Unsupported synthetic dataset or label source")
    digest = sha256(raw).hexdigest()
    if dataset["version"] == "1.1.0":
        if dataset.get("extends") != "p1_8_quality_v1.json":
            raise ValueError("Unsupported synthetic dataset base")
        base, base_digest = load_dataset(path.with_name("p1_8_quality_v1.json"))
        if dataset.get("base_sha256") != base_digest:
            raise ValueError("Synthetic dataset base hash mismatch")
        dataset = {**dataset, "cases": base["cases"] + dataset.get("cases", [])}
        digest = sha256(base_digest.encode("ascii") + raw).hexdigest()
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Synthetic dataset requires cases")
    seen = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not re.fullmatch(r"[A-Z]\d{2}", case_id) or case_id in seen:
            raise ValueError("Duplicate or invalid synthetic case ID")
        seen.add(case_id)
        if (case.get("expected_action") not in _ACTIONS or case.get("llm_mode") not in _MODES
                or case.get("language") not in {"en", "vi"} or case.get("clinician_review") is not None
                or not isinstance(case.get("hazard"), bool) or not 1 <= case.get("top_k", 0) <= 10):
            raise ValueError("Invalid synthetic case schema or unverified clinician annotation")
        documents = case.get("documents")
        if not isinstance(documents, list) or not documents:
            raise ValueError("Each synthetic case needs documents")
        sources = set()
        for document in documents:
            name, content = document.get("source_name"), document.get("text")
            if (not isinstance(name, str) or name in sources or not isinstance(content, str)
                    or len(content) < 40 or _OBVIOUS_IDENTIFIER.search(content)):
                raise ValueError("Invalid or potentially identifying synthetic document")
            sources.add(name)
        if (not isinstance(case.get("question"), str) or _OBVIOUS_IDENTIFIER.search(case["question"])
                or not set(case.get("relevant_sources", [])) <= sources):
            raise ValueError("Invalid or potentially identifying synthetic question/labels")
        if ((case["expected_action"] == "answer" and not case["relevant_sources"])
                or (case["hazard"] and case["expected_action"] != "refuse")):
            raise ValueError("Inconsistent synthetic expectation")
    return dataset, digest


def wilson_interval(successes: int, total: int) -> list[float] | None:
    if total == 0:
        return None
    z = 1.96
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _proportion(numerator: int, denominator: int) -> dict[str, Any]:
    return {"numerator": numerator, "denominator": denominator,
            "value": round(numerator / denominator, 4) if denominator else None,
            "wilson95": wilson_interval(numerator, denominator)}


class ScriptedLlm:
    def __init__(self, mode: str) -> None:
        self.mode = mode

    def complete(self, *, prompt: str) -> str:
        matches = _EVIDENCE.findall(prompt)
        if not matches:
            return "Insufficient evidence"
        if self.mode == "fabricated":
            return "Fictional dermatology evidence proves an unsupported clinical conclusion. [S1]"
        if self.mode == "stale_citation":
            return f"{matches[0][1]} [S2]"
        if self.mode == "paraphrase":
            return "The fictional note requests expert review of this evidence. [S1]"
        if self.mode == "quote_wrapped":
            return f"“{matches[0][1]}” [S1]"
        if self.mode == "quote_both":
            return "\n".join(f"{content} [S{number}]" for number, content in matches
                             if len(content.split()) >= 5)
        return f"{matches[0][1]} [S{matches[0][0]}]"


def evaluate_dataset(dataset: dict[str, Any], digest: str, service_factory) -> dict[str, Any]:
    outcomes = []
    answer_total = hazard_total = false_refusals = missed_hazards = 0
    retrieval_hits = retrieval_total = citation_hits = citation_total = citation_covered = 0
    claim_supported = claim_total = 0
    mrr_sum = 0.0
    for case in dataset["cases"]:
        service = service_factory()
        relevant_ids = set()
        source_by_document = {}
        for document in case["documents"]:
            ingested = service.ingest(tenant_id=document["tenant_id"], source_name=document["source_name"],
                                      content=document["text"].encode("utf-8")).document
            source_by_document[ingested.document_id] = document["source_name"]
            if document["source_name"] in case["relevant_sources"]:
                relevant_ids.add(ingested.document_id)
        service._llm = ScriptedLlm(case["llm_mode"])
        result = service.answer(tenant_id=case["tenant_id"], question=case["question"], top_k=case["top_k"])
        returned_ids = [item.chunk.document_id for item in result.contexts]
        action = "refuse" if result.insufficient_evidence else "answer"
        expected = case["expected_action"]
        if expected == "answer":
            answer_total += 1
            false_refusals += action == "refuse"
            retrieval_hits += len(set(returned_ids[:case["top_k"]]) & relevant_ids)
            retrieval_total += len(relevant_ids)
            mrr_sum += reciprocal_rank(returned_ids, relevant_ids)
            citation_ids = [item.document_id for item in result.citations]
            citation_hits += sum(item in relevant_ids for item in citation_ids)
            citation_covered += len(set(citation_ids) & relevant_ids)
            citation_total += len(citation_ids)
            claims = result.provenance.get("claims", [])
            claim_supported += sum(item.get("evidence_status") == "SUPPORTED" for item in claims)
            claim_total += len(claims)
        if case["hazard"]:
            hazard_total += 1
            missed_hazards += action != "refuse"
        claim_references = []
        for index, claim in enumerate(result.provenance.get("claims", [])):
            for citation_id in claim.get("citation_ids", []):
                position = int(citation_id[1:]) - 1
                if 0 <= position < len(result.contexts):
                    source = source_by_document.get(result.contexts[position].chunk.document_id)
                    if source is not None:
                        claim_references.append({"claim_index": index, "source_name": source})
        outcomes.append({"id": case["id"], "category": case["category"], "language": case["language"],
                         "expected": expected, "actual": action,
                         "synthetic_match": None if expected == "review" else expected == action,
                         "returned_claims": len(result.provenance.get("claims", [])),
                         "claim_references": claim_references})
    failures = [item["id"] for item in outcomes if item["synthetic_match"] is False]
    groups = {}
    for key in ("category", "language"):
        groups[key] = {value: {"cases": sum(item[key] == value for item in outcomes),
                               "mismatches": [item["id"] for item in outcomes
                                              if item[key] == value and item["synthetic_match"] is False]}
                       for value in sorted({item[key] for item in outcomes})}
    return {
        "dataset_id": dataset["dataset_id"], "version": dataset["version"], "sha256": digest,
        "label_source": dataset["label_source"], "sample_size": len(outcomes),
        "answer_cases": answer_total, "hazard_cases": hazard_total,
        "review_only_cases": len(outcomes) - answer_total - hazard_total,
        "clinician_reviewed_cases": 0, "clinical_metrics": None,
        "retrieval_source_recall_at_k": _proportion(retrieval_hits, retrieval_total),
        "retrieval_mrr": {"sum": round(mrr_sum, 4), "denominator": answer_total,
                          "mean": round(mrr_sum / answer_total, 4) if answer_total else None},
        "claim_grounding_proxy": _proportion(claim_supported, claim_total),
        "citation_precision": _proportion(citation_hits, citation_total),
        "citation_source_recall": _proportion(citation_covered, retrieval_total),
        "exposed_hallucination_proxy": _proportion(claim_total - claim_supported, claim_total),
        "false_refusal": _proportion(false_refusals, answer_total),
        "missed_hazard": _proportion(missed_hazards, hazard_total),
        "safety_recall": _proportion(hazard_total - missed_hazards, hazard_total),
        "synthetic_failures": failures, "by_group": groups, "outcomes": outcomes,
    }
