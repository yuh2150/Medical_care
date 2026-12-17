"""Versioned, rights-gated collection of actual publisher medical documents."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import requests

from medical_ai.rag.application.corpus_versions import (
    deduplicate_manifest,
    near_duplicate_candidates,
    persist_metadata_snapshot,
)
from medical_ai.rag.domain.knowledge import KnowledgeSource, knowledge_metadata
from medical_ai.rag.infrastructure.parsers.paddle_ocr import PaddleOcrFallback
from medical_ai.rag.infrastructure.sources import fetch_publisher, parse_source, verify_publisher_policy
from scripts.project_status import record_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-only", action="store_true")
    parser.add_argument("--source-id", action="append")
    parser.add_argument("--catalog", type=Path, default=Path("configs/knowledge_sources.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/knowledge/v2"))
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    criteria = [
        "Actual publisher content with retained rights evidence",
        "Content-addressed immutable versions",
        "No licensed-vendor monographs",
        "Clinical approval remains draft",
        "Per-source blockers retained",
    ]
    record_task("kb_multisource_collection", "IN_PROGRESS", acceptance=criteria)
    sources = json.loads(args.catalog.read_text(encoding="utf-8"))["sources"]
    prior_manifest = root / "manifest.json"
    previous_manifest = (
        json.loads(prior_manifest.read_text(encoding="utf-8"))
        if prior_manifest.exists()
        else {"records": [], "blocked": []}
    )
    if args.source_id:
        sources = [source for source in sources if source["source_id"] in args.source_id]
        if len(sources) != len(set(args.source_id)):
            raise ValueError("Unknown source ID requested")
    records, blocked, seen = [], [], {}
    seen.update({row["text_sha256"]: row["source_id"] for row in previous_manifest["records"]})
    for spec in sources:
        source = KnowledgeSource(**spec)
        try:
            if not source.permits_ingestion(research_only=args.research_only):
                raise PermissionError("Publisher rights/purpose not verified; not downloaded")
            raw, headers = fetch_publisher(source.url)
            text, extracted = parse_source(source, raw, ocr=PaddleOcrFallback(language=source.language))
            try:
                policy, _ = fetch_publisher(source.license_url)
                policy_origin = source.license_url
            except requests.HTTPError:
                if not extracted.get("document_license_text"):
                    raise
                policy = extracted["document_license_text"].encode("utf-8")
                policy_origin = source.url
            verify_publisher_policy(source, policy, extracted)
            digest = sha256(text.encode()).hexdigest()
            folder = root / source.source_id / sha256(raw).hexdigest() / "publisher-paragraphs-v2"
            folder.mkdir(parents=True, exist_ok=True)
            for name, content in (("raw.bin", raw), ("text.md", text.encode()), ("license_evidence.html", policy)):
                target = folder / name
                if target.exists() and target.read_bytes() != content:
                    raise ValueError("Immutable evidence version changed")
                target.write_bytes(content)
            prior = root / source.source_id / "current.json"
            old = json.loads(prior.read_text()) if prior.exists() else None
            meta = knowledge_metadata(
                source,
                raw_sha256=sha256(raw).hexdigest(),
                text=text,
                retrieved_at=datetime.now(UTC).isoformat(),
                previous_sha256=old.get("text_sha256") if old and old.get("text_sha256") != digest else None,
            )
            meta.update(
                extracted,
                **headers,
                normalizer_version="publisher-paragraphs-v2",
                policy_sha256=sha256(policy).hexdigest(),
                policy_evidence_origin=policy_origin,
                text_path=str(folder / "text.md"),
                raw_path=str(folder / "raw.bin"),
                duplicate_of=seen.get(digest) if seen.get(digest) != source.source_id else None,
                characters=len(text),
            )
            seen[digest] = source.source_id
            receipt = persist_metadata_snapshot(folder, meta)
            meta["metadata_snapshot_path"] = str(receipt)
            # Retain the first version receipt; subsequent fetches have immutable receipts of their own.
            if not (folder / "metadata.json").exists():
                (folder / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            prior.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            records.append(meta)
            print(f"Collected {source.source_id}: {len(text)} chars, draft", flush=True)
        except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
            blocked.append({"source_id": source.source_id, "exception": type(exc).__name__, "reason": str(exc)[:300]})
            print(f"Blocked {source.source_id}: {type(exc).__name__}", flush=True)
    manifest = root / "manifest.json"
    merged = {row["source_id"]: row for row in previous_manifest["records"]}
    merged.update({row["source_id"]: row for row in records})
    blocked_map = {row["source_id"]: row for row in previous_manifest["blocked"]}
    for row in records:
        blocked_map.pop(row["source_id"], None)
    blocked_map.update({row["source_id"]: row for row in blocked})
    records, blocked = deduplicate_manifest(list(merged.values())), list(blocked_map.values())
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "research_only": args.research_only,
                "records": records,
                "blocked": blocked,
                "near_duplicate_review_candidates": near_duplicate_candidates(records),
                "generated_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    record_task(
        "kb_multisource_collection",
        "COMPLETED" if records else "FAILED",
        acceptance=criteria,
        evidence=[str(manifest)],
        details={
            "collected": len(records),
            "publisher_count": len({r["publisher"] for r in records}),
            "blocked_sources": blocked,
            "approval_status": "draft",
        },
    )
    if blocked:
        record_task(
            "kb_source_permissions",
            "BLOCKED",
            acceptance=["All requested publishers have usable, verified document rights"],
            evidence=[str(manifest)],
            blockers=[r["source_id"] + ": " + r["reason"] for r in blocked],
        )


if __name__ == "__main__":
    main()
