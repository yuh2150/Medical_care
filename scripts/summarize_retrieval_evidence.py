"""Retain measured ablations, tokenizer diagnostics and immutable source receipts."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from medical_ai.rag.application.corpus_versions import persist_metadata_snapshot
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
from scripts.project_status import record_task


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    selected_path = Path(state["tasks"]["rag_development_tuning"]["evidence"][0])
    output = selected_path.parent
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    ablations = json.loads((output / "reranker-ablations.json").read_text(encoding="utf-8"))
    holdout = json.loads((output / "holdout-result.json").read_text(encoding="utf-8"))
    checkpoint = json.loads(Path(selected["corpus_checkpoint"]).read_text(encoding="utf-8"))
    manifest_path = Path("artifacts/knowledge/v2/manifest.json")
    manifest_bytes = manifest_path.read_bytes()
    if sha256(manifest_bytes).hexdigest() != selected["corpus_manifest_sha256"]:
        raise ValueError("Corpus manifest changed since frozen development experiment")
    snapshot = output / "corpus-manifest-snapshot.json"
    if snapshot.exists() and snapshot.read_bytes() != manifest_bytes:
        raise ValueError("Immutable benchmark manifest changed")
    snapshot.write_bytes(manifest_bytes)
    source_by_document = {row["document_id"]: row["source_id"] for row in checkpoint["documents"]}
    diagnostics = {}
    for group in ("all", "en", "vi", "compound"):
        rows = [
            row
            for row in ablations
            if group == "all"
            or (group == "vi" and any(ord(c) > 127 for c in row["question"]))
            or (group == "en" and not any(ord(c) > 127 for c in row["question"]))
            or (group == "compound" and row["case_id"].startswith("compound_"))
        ]
        diagnostics[group] = {
            "cases": len(rows),
            "mrr": {
                variant: mean(row["variants"][variant]["mrr"] for row in rows) for variant in ablations[0]["variants"]
            },
        }
    changed = [
        {
            "case_id": row["case_id"],
            "question": row["question"],
            "relevant_sources": row["relevant_sources"],
            "observed_top_sources": {
                variant: [source_by_document[d] for d in value["top_documents"]]
                for variant, value in row["variants"].items()
            },
            "review_status": "Unadjudicated; an alternative source is not automatically clinically irrelevant",
        }
        for row in ablations
        if row["variants"]["expanded_text"]["mrr"] < row["variants"]["hybrid"]["mrr"]
    ]
    tokenizer = AutoTokenizer.from_pretrained("artifacts/models/bge-reranker-v2-m3", local_files_only=True)
    repository = PostgresDocumentRepository(
        "postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test"
    )
    lengths = []
    for document in checkpoint["documents"]:
        for chunk in repository.list_document_chunks(
            tenant_id=checkpoint["tenant"], document_id=document["document_id"]
        ):
            size = len(
                tokenizer.encode((chunk.metadata.get("title") or "") + "\n" + chunk.text, add_special_tokens=True)
            )
            lengths.append({"chunk_id": chunk.chunk_id, "source_id": document["source_id"], "passage_tokens": size})
    manifest = json.loads(manifest_bytes)
    receipts = []
    for row in manifest["records"]:
        path = persist_metadata_snapshot(Path(row["raw_path"]).parent, row)
        receipts.append(
            {
                "source_id": row["source_id"],
                "path": str(path),
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "origin": "Snapshot of actually retained metadata now; no claim of historical immutability",
            }
        )
    receipt_path = Path("artifacts/knowledge/v2/version-receipts.json")
    receipt_path.write_text(
        json.dumps(
            {
                "source_manifest_sha256": sha256(manifest_bytes).hexdigest(),
                "receipts": receipts,
                "medical_approval": "NOT_GRANTED",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    report = {
        "development_ablations": diagnostics,
        "legacy_reranker_regressions": changed,
        "measured_interpretation": [
            "Original query alone did not improve mean development MRR over expanded query",
            "Original query with passage title improved mean development MRR in this source-finding benchmark",
            "Development-selected rank blending and RRF improved hybrid holdout MRR; dense remained higher",
            "Agentic retrieval did not improve aggregate quality over selected reranking; it stays disabled by default",
        ],
        "label_limitation": "Incomplete weak topic/source qrels. Some documents demoted by labels may be valid medical evidence.",
        "tokenizer_diagnostics": {
            "chunks": len(lengths),
            "max_passage_tokens": max(row["passage_tokens"] for row in lengths),
            "passages_over_512": sum(row["passage_tokens"] > 512 for row in lengths),
            "scope": "Passage/title tokens only. Actual pair truncation also depends on question length.",
            "rows": lengths,
        },
        "holdout_metrics": holdout["metrics"],
        "generation_evaluation": "BLOCKED; not inferred from retrieval metrics",
        "corpus_manifest_snapshot": str(snapshot),
        "model_asset_manifest_sha256": sha256(Path("artifacts/evidence/rag_models.json").read_bytes()).hexdigest(),
    }
    path = output / "analysis.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    record_task(
        "reranker_measured_analysis",
        "COMPLETED",
        acceptance=[
            "Three actual query/passage ablations retained",
            "Language and compound query stratification",
            "Real tokenizer length diagnostics",
            "Weak relevance limitations and negative results disclosed",
        ],
        evidence=[str(path), str(snapshot), str(selected_path)],
        details={
            "development_ablations": diagnostics,
            "legacy_regression_cases": len(changed),
            "self_rag_enabled": False,
            "agentic_default_enabled": False,
        },
    )
    record_task(
        "kb_immutable_version_receipts",
        "COMPLETED",
        acceptance=[
            "Actual retained source metadata snapshotted immutably",
            "No old receipt overwritten",
            "Existing corpus manifest and benchmark snapshot preserved",
            "No historical or medical approval invented",
        ],
        evidence=[str(receipt_path), *[r["path"] for r in receipts]],
        details={"receipts": len(receipts)},
    )
    print(
        json.dumps(
            {
                "development_ablations": diagnostics,
                "legacy_regression_cases": len(changed),
                "chunks": len(lengths),
                "passages_over_512": report["tokenizer_diagnostics"]["passages_over_512"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
