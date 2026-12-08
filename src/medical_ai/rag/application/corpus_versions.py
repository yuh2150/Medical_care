"""Immutable publisher receipts and review-only duplicate candidates."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path


def persist_metadata_snapshot(folder: Path, metadata: dict) -> Path:
    payload = json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    path = folder / "receipts" / (sha256(payload).hexdigest() + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise ValueError("Immutable metadata snapshot mismatch") from None
    return path


def deduplicate_manifest(records: list[dict]) -> list[dict]:
    groups = {}
    for row in records:
        groups.setdefault(row["text_sha256"], []).append(row["source_id"])
    return [
        dict(
            row,
            duplicate_of=(
                min(groups[row["text_sha256"]]) if row["source_id"] != min(groups[row["text_sha256"]]) else None
            ),
        )
        for row in records
    ]


def near_duplicate_candidates(records: list[dict], *, threshold: float = 0.9) -> list[dict]:
    if not 0.8 <= threshold <= 1:
        raise ValueError("Duplicate review threshold invalid")
    shingles = {}
    for row in records:
        words = Path(row["text_path"]).read_text(encoding="utf-8").casefold().split()
        shingles[row["source_id"]] = {tuple(words[i : i + 5]) for i in range(max(0, len(words) - 4))}
    candidates = []
    for i, left in enumerate(records):
        a = shingles[left["source_id"]]
        for right in records[i + 1 :]:
            b = shingles[right["source_id"]]
            if (
                not a
                or not b
                or left["language"] != right["language"]
                or min(len(a), len(b)) / max(len(a), len(b)) < threshold
            ):
                continue
            score = len(a & b) / len(a | b)
            if score >= threshold:
                candidates.append(
                    {
                        "sources": sorted([left["source_id"], right["source_id"]]),
                        "word_shingle_jaccard": score,
                        "action": "REVIEW_ONLY",
                    }
                )
    return candidates
