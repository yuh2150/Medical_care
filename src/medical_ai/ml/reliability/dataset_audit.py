from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import pandas as pd


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def audit_manifests(root: str | Path) -> dict:
    root = Path(root)
    frames: dict[str, pd.DataFrame] = {}
    splits: dict[str, dict] = {}
    for split in ("train", "val", "test"):
        path = root / split / "manifest.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {split} manifest: {path}")
        frame = pd.read_csv(path)
        required = {"image_id", "dx", "image_path"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{split} manifest lacks required columns")
        group_key = "lesion_id" if "lesion_id" in frame.columns else "image_id"
        groups = frame[group_key].where(frame[group_key].notna(), frame["image_id"]).astype(str)
        frames[split] = frame.assign(_audit_group=groups)
        splits[split] = {
            "manifest_sha256": file_sha256(path),
            "rows": len(frame),
            "groups": int(groups.nunique()),
            "class_distribution": {
                str(key): int(value) for key, value in frame["dx"].value_counts().sort_index().items()
            },
            "missing_images": int(sum(not Path(value).is_file() for value in frame["image_path"])),
            "group_key": group_key,
        }
    overlaps = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = set(frames[left]["_audit_group"]) & set(frames[right]["_audit_group"])
        overlaps[f"{left}_{right}"] = {"count": len(overlap), "sample": sorted(overlap)[:10]}
    leakage_free = all(item["count"] == 0 for item in overlaps.values())
    files_complete = all(item["missing_images"] == 0 for item in splits.values())
    return {
        "dataset": "HAM10000",
        "splits": splits,
        "group_overlap": overlaps,
        "leakage_check_passed": leakage_free,
        "files_complete": files_complete,
        "calibration_eligible": leakage_free and files_complete,
    }
