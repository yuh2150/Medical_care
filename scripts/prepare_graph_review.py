"""Export real source spans for independent review. Predictions never become gold labels."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from medical_ai.knowledge_graph.application.extraction import OntologyRegistry
from medical_ai.knowledge_graph.domain.models import Assertion
from medical_ai.knowledge_graph.domain.validation import validate_evidence
from scripts.knowledge_graph_status import kg_task
from scripts.knowledge_runtime import attach_runtime


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    root = Path(state["knowledge_graph"]["latest_draft_run"]).parent
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    runtime = attach_runtime(checkpoint_path=result["checkpoint_path"])
    checkpoint = runtime["checkpoint"]
    manifest = json.loads((root / "corpus-manifest.json").read_text(encoding="utf-8"))
    sources = {row["source_id"]: row for row in manifest["records"]}
    benchmark = json.loads(Path("configs/retrieval_benchmark_v2.json").read_text(encoding="utf-8"))
    assignments = {}
    for family in benchmark["families"]:
        for source in family["sources"]:
            previous = assignments.setdefault(source, family["split"])
            if previous != family["split"]:
                raise ValueError("Source family appears in development and holdout")
    chunks_by_id, forms = {}, []
    for indexed in checkpoint["documents"]:
        source = sources[indexed["source_id"]]
        document = runtime["repository"].get_document(document_id=indexed["document_id"])
        chunks = runtime["repository"].list_document_chunks(
            tenant_id=checkpoint["tenant"], document_id=document.document_id
        )
        for chunk in chunks:
            chunks_by_id[chunk.chunk_id] = (chunk, document)
            forms.append(
                {
                    "document_id": document.document_id,
                    "chunk_id": chunk.chunk_id,
                    "source_id": indexed["source_id"],
                    "source_uri": source["url"],
                    "language": source["language"],
                    "license_id": source["license_id"],
                    "source_text_sha256": source["text_sha256"],
                    "chunk_sha256": sha256(chunk.text.encode()).hexdigest(),
                    "chunk_start_offset": chunk.start_offset,
                    "text": chunk.text,
                    "source_group": indexed["source_id"],
                    "split": assignments.get(indexed["source_id"], "unassigned_do_not_evaluate"),
                    "gold_mentions": None,
                    "gold_concept_ids": None,
                    "gold_relations": None,
                    "gold_negation_context": None,
                    "reviewer_id": None,
                    "second_reviewer_id": None,
                    "adjudication": None,
                }
            )
    predictions = json.loads((root / "mentions-for-independent-review.json").read_text(encoding="utf-8"))
    for row in predictions:
        chunk, _ = chunks_by_id[row["chunk_id"]]
        prediction = row["prediction"]
        assert chunk.text[prediction["start"] : prediction["end"]] == prediction["surface"]
        assert sha256(chunk.text.encode()).hexdigest() == row["chunk_sha256"]
        assert row["clinical_gold_annotation"] is None and row["independent_reviewer"] is None
    assertions = [
        Assertion.model_validate(row) for row in json.loads((root / "assertions.json").read_text(encoding="utf-8"))
    ]
    for assertion in assertions:
        chunk, document = chunks_by_id[assertion.evidence.chunk_id]
        assert validate_evidence(assertion, chunk, document)
        assert assertion.review_status != "approved"
    registry_path = Path("configs/knowledge_graph/ontology_registry.json")
    registry_data = json.loads(registry_path.read_text(encoding="utf-8"))
    registry = OntologyRegistry(registry_data["entries"])
    assert not registry_data["serving_ontology_enabled"]
    assert all(not entry["rights_verified"] and not entry["aliases_reviewed"] for entry in registry.entries.values())
    output = Path("artifacts/evidence/knowledge_graph/review") / uuid4().hex
    output.mkdir(parents=True)
    packet = {
        "snapshot_id": result["scope"]["snapshot_id"],
        "clinical_approval_granted": False,
        "independently_reviewed_samples": 0,
        "instructions": "Annotate original source first, independently of model predictions; preserve exact offsets, NIL/ambiguity and all qualifiers. A source-finding qrel is not a clinical relation or answer label.",
        "source_forms": forms,
        "predictions_separate_from_review_forms": str(root / "mentions-for-independent-review.json"),
        "candidate_relations_for_separate_review": str(root / "assertions.json"),
        "graph_qa_gold": None,
        "annotation_agreement": None,
        "required_independent_qa_strata": [
            "single-hop",
            "multi-hop",
            "NIL",
            "ambiguous",
            "conflicting",
            "unsupported",
            "revoked",
            "EN",
            "VI",
        ],
    }
    packet_path = output / "independent-review-packet.json"
    packet_path.write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
    receipt = {
        "actual_documents": len(checkpoint["documents"]),
        "actual_source_chunks": len(forms),
        "predicted_mentions_exact_spans_verified": len(predictions),
        "candidate_assertions_exact_evidence_verified": len(assertions),
        "chunk_languages": dict(Counter(row["language"] for row in forms)),
        "reviewed_samples": 0,
        "clinical_approvals": 0,
        "source_family_split_exclusive": True,
        "split_chunk_counts": dict(Counter(row["split"] for row in forms)),
        "enabled_ontology_mappings": 0,
        "ontology_namespaces": sorted(registry.entries),
        "packet_sha256": sha256(packet_path.read_bytes()).hexdigest(),
    }
    receipt_path = output / "result.json"
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    kg_task(
        "KG-002",
        "BLOCKED",
        evidence=list(dict.fromkeys([*state["tasks"]["KG-002"]["evidence"], str(registry_path), str(receipt_path)])),
        details={
            **receipt,
            "blocker_type": "EXPERT_REVIEW",
            "licensed_draft_registry": state["knowledge_graph"].get("draft_terminology_registry"),
        },
        blockers=[
            "Licensed MeSH 2026/CC0 Vietnamese draft terms imported separately. Serving registry remains disabled until independent alias/type review; licence permission does not grant clinical approval.",
        ],
    )
    kg_task(
        "KG-003",
        "BLOCKED",
        evidence=list(
            dict.fromkeys(
                [
                    str(packet_path),
                    str(receipt_path),
                    str(root / "mentions-for-independent-review.json"),
                    *state["tasks"]["KG-003"]["evidence"],
                ]
            )
        ),
        details=receipt,
        blockers=[
            "Current corpus packet has no locally invented gold. Published independent NCBI English disease annotations are evaluated separately; seven-type Vietnamese, relation and clinical GraphRAG QA adjudication remain unavailable.",
        ],
    )
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
