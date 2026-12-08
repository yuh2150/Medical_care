"""Create NEW manifests referencing original HAM10000 images, preserving old artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256
from medical_ai.ml.reliability.splits import lesion_partitions
from scripts.project_status import record_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("artifacts/data_ingestion/raw"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/skin_v2/dataset"))
    args = parser.parse_args()
    acceptance = [
        "Every source row assigned once",
        "lesion/image/hash overlap zero",
        "All images exist",
        "Source and split SHA256 retained",
    ]
    record_task("skin_dataset", "IN_PROGRESS", acceptance=acceptance)
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite an existing dataset version")
    sources = list(args.raw.rglob("HAM10000_metadata.csv"))
    if len(sources) != 1:
        raise ValueError("Exactly one source metadata file is required")
    frame = pd.read_csv(sources[0])
    paths = {}
    for path in args.raw.rglob("*.jpg"):
        # Some archives contain duplicate directory copies. Only accept identical bytes.
        if path.stem in paths and file_sha256(paths[path.stem]) != file_sha256(path):
            raise ValueError("Ambiguous source image")
        paths[path.stem] = path
    if not set(frame.image_id).issubset(paths):
        raise ValueError("Source images are missing")
    frame["image_path"] = frame.image_id.map(lambda key: paths[key].resolve().as_posix())
    frame["image_sha256"] = frame.image_path.map(file_sha256)
    parts = lesion_partitions(frame)
    for name, part in parts.items():
        target = args.output / name / "manifest.csv"
        target.parent.mkdir(parents=True, exist_ok=True)
        part.to_csv(target, index=False)
    transform = {
        "image_size": [224, 224],
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "class_labels": sorted(frame.dx.unique().tolist()),
        "split_group_key": "lesion_id",
        "split_seed": 42,
        "augmentation_by_split": {
            "train": {
                "horizontal_flip": {"enabled": True, "probability": 0.5},
                "rotation": {"enabled": True, "degrees": 30},
            }
        },
    }
    (args.output / "transforms_config.json").write_text(json.dumps(transform, indent=2), encoding="utf-8")
    report = {
        **audit_manifests(args.output),
        "source_metadata_sha256": file_sha256(sources[0]),
        "source_rows": len(frame),
        "source_image_bytes_hashed": True,
        "seed": 42,
        "old_checkpoint_used": False,
        "test_usage": "locked; never used for training or selection",
    }
    report_path = args.output / "split_evidence.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["calibration_eligible"]:
        raise RuntimeError("Dataset gate failed")
    record_task(
        "skin_dataset",
        "COMPLETED",
        acceptance=acceptance,
        evidence=[str(report_path)],
        details={
            "rows": {k: len(v) for k, v in parts.items()},
            "overlap": {k: v["count"] for k, v in report["group_overlap"].items()},
        },
    )
    print(json.dumps({"rows": {k: len(v) for k, v in parts.items()}, "leakage_check_passed": True}), flush=True)


if __name__ == "__main__":
    main()
