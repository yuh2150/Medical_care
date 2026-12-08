"""Diagnose existing DEVELOPMENT outputs only. No old test labels or scores are used for selection."""

import json
import re
from collections import Counter
from pathlib import Path
from uuid import uuid4

from medical_ai.knowledge_graph.application.terminology import DraftTerminologyIndex
from scripts.evaluate_disease_linking import parse_pubtator
from scripts.knowledge_graph_status import kg_task


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    report = json.loads(Path(state["knowledge_graph"]["latest_ncbi_evaluation"]).read_text(encoding="utf-8"))["splits"][
        "development"
    ]
    docs = {
        d["document_id"]: d
        for d in parse_pubtator(
            Path("artifacts/evidence/knowledge_graph/ncbi_disease/NCBIdevelopset_corpus.txt").read_text(
                encoding="utf-8"
            )
        )
    }
    index = DraftTerminologyIndex(
        json.loads(Path(state["knowledge_graph"]["draft_terminology_registry"]).read_text(encoding="utf-8"))
    )
    ner_errors, link_errors = Counter(), Counter()
    examples = []
    for row in report["ner_predictions"]:
        expected = {tuple(span) for span in row["gold_spans"]}
        found = {(m["start"], m["end"]) for m in row["predictions"]}
        for start, end in expected - found:
            kind = (
                "missed_boundary_overlap" if any(start < b and a < end for a, b in found) else "missed_no_disease_span"
            )
            ner_errors[kind] += 1
        for start, end in found - expected:
            kind = (
                "false_positive_boundary_overlap"
                if any(start < b and a < end for a, b in expected)
                else "spurious_span"
            )
            ner_errors[kind] += 1
    for row in report["rows"]:
        if row["correct_mesh_link"] or not row["single_namespace_supported"]:
            continue
        document = docs[row["document_id"]]
        start, end = row["span"]
        text = document["text"][start:end]
        gold = set(re.findall(r"\bD\d+\b", row["gold_concepts"]))
        candidates = index.rank(text, context=document["text"], entity_type="Disease")
        if not candidates:
            kind = (
                "type_filter"
                if any(code in index.terms and "Disease" not in index.terms[code]["entity_types"] for code in gold)
                else "candidate_generation_empty"
            )
        elif not gold.intersection(c["code"] for c in candidates):
            kind = "candidate_recall_failure"
        elif row["prediction"]["linking_status"] == "NIL":
            kind = "nil_threshold_or_ambiguity"
        else:
            kind = "reranker_wrong_candidate"
        link_errors[kind] += 1
        if len(examples) < 25:
            examples.append(
                {
                    "surface": text,
                    "reason": kind,
                    "gold": sorted(gold),
                    "top_candidates": [c["code"] for c in candidates],
                }
            )
    result = {
        "split": "development_only",
        "documents": len(docs),
        "ner_errors": dict(ner_errors),
        "linking_errors": dict(link_errors),
        "examples": examples,
        "old_holdout_used_for_tuning": False,
        "interpretation": "Candidate recall/type filtering and NIL rejection are distinct from ranking; missing disease spans dominate NER errors. Other generic semantic types were not retained in the old raw output and are not guessed.",
    }
    output = Path("artifacts/evidence/knowledge_graph/development_diagnosis") / uuid4().hex
    output.mkdir(parents=True)
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for task in ("KG-004", "KG-005"):
        current = state["tasks"][task]
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(path), *current["evidence"]],
            details={"development_diagnosis": {k: v for k, v in result.items() if k != "examples"}},
            blockers=[
                "Development failure modes measured; clinical EN/VI quality gates remain unmet and no approvals are inferred."
            ],
        )
    print(json.dumps({"ner_errors": dict(ner_errors), "linking_errors": dict(link_errors)}), flush=True)


if __name__ == "__main__":
    main()
