"""Pinned Kaggle 22-class image dataset; no fabricated patient or clinical metadata."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from .data import duplicate_groups, file_sha256, image_facts, save
from .taxonomy import SKIN22_CLASSES, skin22_mapping

HANDLE = "pacificrm/skindiseasedataset"
VERSION = 6


def download(output: Path) -> dict:
    import kagglehub

    if output.exists():
        raise FileExistsError("Use a new provenance output; original images are never overwritten")
    response = requests.get(f"https://www.kaggle.com/api/v1/datasets/view/{HANDLE}", timeout=30)
    response.raise_for_status()
    info = response.json()
    if info.get("currentVersionNumber") != VERSION:
        raise ValueError("Upstream version changed; review pinned-version provenance before downloading")
    path = Path(kagglehub.dataset_download(f"{HANDLE}/versions/{VERSION}")).resolve()
    output.mkdir(parents=True)
    save(output / "kaggle-metadata.json", info)
    receipt = {
        "dataset": "SKIN22",
        "handle": HANDLE,
        "version": VERSION,
        "source_root": str(path),
        "license_declared": info.get("licenseName"),
        "label_provenance": "UPLOADER_CLASS_FOLDERS_NOT_VERIFIED_PHYSICIAN_LABELS",
        "metadata_sha256": file_sha256(output / "kaggle-metadata.json"),
        "license_review_status": "UPSTREAM_IMAGE_RIGHTS_REQUIRE_REVIEW",
        "clinical_release": "BLOCKED",
    }
    save(output / "provenance.json", receipt)
    return receipt


def dataset_root(source: Path) -> Path:
    candidates = [p.parent for p in source.rglob("train") if p.is_dir() and (p.parent / "test").is_dir()]
    if (source / "train").is_dir() and (source / "test").is_dir():
        candidates.append(source)
    candidates = sorted({p.resolve() for p in candidates})
    if len(candidates) != 1:
        raise ValueError("Expected exactly one source train/test directory pair")
    return candidates[0]


def source_rows(source: Path) -> tuple[pd.DataFrame, dict]:
    root = dataset_root(source)
    canonical = {re.sub("[^a-z0-9]", "", label.lower()): label for label in SKIN22_CLASSES}
    canonical["seborrheickeratoses"] = "Seborrh_Keratoses"
    rows, folder_maps = [], {}
    for split in ("train", "test"):
        directories = sorted(p for p in (root / split).iterdir() if p.is_dir())
        labels = {}
        for folder in directories:
            key = re.sub("[^a-z0-9]", "", folder.name.lower())
            if key not in canonical or canonical[key] in labels.values():
                raise ValueError(f"Unrecognized or duplicate class folder: {folder.name}")
            labels[folder.name] = canonical[key]
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    if not path.resolve().is_relative_to(root):
                        raise ValueError("Image escapes dataset root")
                    rows.append(
                        {
                            "image_path": str(path.resolve()),
                            "relative_image_path": path.relative_to(root).as_posix(),
                            "label": canonical[key],
                            "official_split": split.upper(),
                        }
                    )
        if set(labels.values()) != set(SKIN22_CLASSES):
            raise ValueError(f"{split} does not contain the original 22 classes")
        folder_maps[split] = labels
    frame = pd.DataFrame(rows)
    identity = root / "patients.csv"
    if identity.is_file():
        patients = pd.read_csv(identity, dtype=str, keep_default_na=False)
        if (
            not {"relative_image_path", "patient_id"}.issubset(patients)
            or patients.relative_image_path.duplicated().any()
        ):
            raise ValueError("Invalid supplied patient identity mapping")
        frame = frame.merge(
            patients[["relative_image_path", "patient_id"]], on="relative_image_path", how="left", validate="one_to_one"
        )
        if frame.patient_id.isna().any() or frame.patient_id.str.strip().eq("").any():
            raise ValueError("Incomplete real patient mapping")
    return frame, {
        "source_root": str(root),
        "folders": folder_maps,
        "patient_ids_available": identity.is_file(),
        "patient_mapping_sha256": file_sha256(identity) if identity.is_file() else None,
    }


def prepare(source: Path, output: Path, *, provenance: Path, seed=42, minimum_images=30) -> dict:
    if output.exists():
        raise FileExistsError("Use a new immutable prepared dataset")
    if minimum_images < 1:
        raise ValueError("Minimum class images must be positive")
    receipt = json.loads((provenance / "provenance.json").read_text(encoding="utf-8"))
    if (
        receipt.get("dataset") != "SKIN22"
        or receipt.get("version") != VERSION
        or receipt.get("license_declared") != "CC0: Public Domain"
        or receipt.get("metadata_sha256") != file_sha256(provenance / "kaggle-metadata.json")
        or Path(receipt["source_root"]).resolve() != source.resolve()
    ):
        raise PermissionError("Pinned dataset/license provenance is absent or mismatched")
    original, audit = source_rows(source)
    valid, failures = [], []
    for row in original.to_dict("records"):
        try:
            valid.append({**row, **image_facts(Path(row["image_path"]))})
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            failures.append({"image": row["relative_image_path"], "reason": type(exc).__name__ + ":" + str(exc)[:100]})
    if not valid:
        raise ValueError("No valid images")
    frame = duplicate_groups(pd.DataFrame(valid))
    # Preserve real patient identity when supplied; otherwise grouping is duplicate identity only.
    parents = {x: x for x in frame.near_group}

    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    if audit["patient_ids_available"]:
        for _, sub in frame.groupby("patient_id"):
            groups = sub.near_group.tolist()
            for group in groups[1:]:
                parents[find(group)] = find(groups[0])
    frame["group_id"] = frame.near_group.map(find)
    conflicts = set(frame.groupby("near_group").filter(lambda x: x.label.nunique() > 1).near_group)
    crossed = set(frame.groupby("group_id").filter(lambda x: x.official_split.nunique() > 1).group_id)
    quarantine = frame.near_group.isin(conflicts) | (frame.group_id.isin(crossed) & frame.official_split.eq("TRAIN"))
    excluded = frame[quarantine].copy()
    frame = frame[~quarantine].copy()
    exact_duplicates = frame.duplicated(["official_split", "pixel_sha256"])
    duplicate_rows = frame[exact_duplicates].copy()
    frame = frame[~exact_duplicates].copy()
    frame["case_id"] = frame.group_id  # Evaluation unit is a duplicate group, not an invented patient/case.
    frame["split"] = "test"
    rng = random.Random(seed)
    development = frame[frame.official_split == "TRAIN"]
    signatures = development.groupby("group_id").label.agg(lambda values: "|".join(sorted(set(values))))
    allocation = {}
    for signature in sorted(signatures.unique()):
        groups = sorted(signatures[signatures == signature].index)
        if len(groups) < 4:
            raise ValueError(f"Too few development groups for {signature}; no forced split")
        rng.shuffle(groups)
        val_count, cal_count = max(1, round(len(groups) * 0.15)), max(1, round(len(groups) * 0.10))
        for i, group in enumerate(groups):
            allocation[group] = "val" if i < val_count else "calibration" if i < val_count + cal_count else "train"
    mask = frame.official_split.eq("TRAIN")
    frame.loc[mask, "split"] = frame.loc[mask, "group_id"].map(allocation)
    distribution = lambda data: [
        {
            "class": label,
            "split": split,
            "images": len(sub),
            "duplicate_groups": sub.group_id.nunique() if "group_id" in sub else None,
            "patients": int(sub.patient_id.nunique()) if "patient_id" in sub else None,
        }
        for (label, split), sub in data.groupby(["label", "split" if "split" in data else "official_split"])
    ]
    ready = set(frame.label) == set(SKIN22_CLASSES) and all(
        len(sub) >= minimum_images and set(sub.split) == {"train", "val", "calibration", "test"}
        for _, sub in frame.groupby("label")
    )
    output.mkdir(parents=True)
    frame.to_csv(output / "manifest.csv", index=False)
    excluded[["relative_image_path", "label", "official_split"]].to_csv(output / "quarantine.csv", index=False)
    save(output / "class_mapping.json", {"classes": skin22_mapping()})
    result = {
        **audit,
        "schema_version": 3,
        "dataset": "SKIN22",
        "dataset_version": VERSION,
        "classes": list(SKIN22_CLASSES),
        "status": "VALIDATED" if ready else "BLOCKED",
        "images": len(frame),
        "original_images": len(original),
        "class_distribution_before": distribution(original),
        "class_distribution": distribution(frame),
        "invalid_images": failures,
        "conflicting_near_groups": len(conflicts),
        "cross_holdout_groups": len(crossed),
        "quarantined_images": len(excluded),
        "removed_exact_duplicates": len(duplicate_rows),
        "test_protocol": "OFFICIAL_TEST_FILTERED_WITH_TRAIN_OVERLAP_QUARANTINE"
        if len(excluded) or len(duplicate_rows) or failures
        else "OFFICIAL_TEST_PRESERVED",
        "patient_identity_scope": "SOURCE_PATIENT_ID"
        if audit["patient_ids_available"]
        else "DUPLICATE_GROUP_ONLY_NOT_PATIENT_INDEPENDENCE",
        "manifest_sha256": file_sha256(output / "manifest.csv"),
        "mapping_sha256": file_sha256(output / "class_mapping.json"),
        "provenance_path": str(provenance.resolve()),
        "provenance_sha256": file_sha256(provenance / "provenance.json"),
        "minimum_cases": minimum_images,
        "max_cases": None,
        "taxonomy_reviewed": False,
        "license_declared": receipt["license_declared"],
        "rights_review_required": True,
        "label_provenance": receipt["label_provenance"],
        "seed": seed,
        "test_consumed": False,
        "clinical_release": "BLOCKED",
    }
    save(output / "validation.json", result)
    return result


def audit(dataset: Path, output: Path, *, workers: int = 4) -> dict:
    """Reconcile every original image to a frozen manifest without changing data or splits."""
    from concurrent.futures import ThreadPoolExecutor

    from .data import validate_manifest

    if output.exists():
        raise FileExistsError("Keep audit evidence immutable")
    prepared, receipt = validate_manifest(dataset)
    if receipt.get("dataset") != "SKIN22":
        raise ValueError("This source reconciliation is for the pinned SKIN22 profile")
    original, source = source_rows(Path(receipt["source_root"]))
    records = original.to_dict("records")

    def inspect_record(row):
        try:
            return {**row, **image_facts(Path(row["image_path"]))}, None
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            return None, {
                **row,
                "reason": "LOW_RESOLUTION" if str(exc) == "low_resolution" else "INVALID_IMAGE",
                "detail": str(exc)[:100],
            }

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), 8))) as pool:
        results = list(pool.map(inspect_record, records))
    valid = duplicate_groups(pd.DataFrame([row for row, _ in results if row is not None]))
    invalid = [failure for _, failure in results if failure is not None]
    conflicts = set(valid.groupby("near_group").filter(lambda x: x.label.nunique() > 1).near_group)
    # The current pinned release has no patient IDs; do not invent them or merge new case identities.
    if source["patient_ids_available"]:
        raise ValueError("Patient-mapped releases require a separately reviewed reconciliation protocol")
    crossed = set(valid.groupby("near_group").filter(lambda x: x.official_split.nunique() > 1).near_group)
    valid["reason"] = "RETAINED"
    valid.loc[valid.near_group.isin(crossed) & valid.official_split.eq("TRAIN"), "reason"] = (
        "TRAIN_TEST_DUPLICATE_OVERLAP"
    )
    valid.loc[valid.near_group.isin(conflicts), "reason"] = "NEAR_DUPLICATE_LABEL_CONFLICT"
    retained_candidates = valid[valid.reason == "RETAINED"]
    duplicates = retained_candidates.duplicated(["official_split", "pixel_sha256"])
    valid.loc[retained_candidates[duplicates].index, "reason"] = "EXACT_PIXEL_DUPLICATE"
    ledger = pd.concat([valid, pd.DataFrame(invalid)], ignore_index=True)
    if set(ledger.loc[ledger.reason == "RETAINED", "relative_image_path"]) != set(prepared.relative_image_path):
        raise ValueError("Recomputed source decisions do not match the frozen manifest; never silently rebuild splits")
    if len(ledger) != len(original) or ledger.relative_image_path.duplicated().any():
        raise ValueError("Source ledger is incomplete or ambiguous")
    output.mkdir(parents=True)
    columns = ["relative_image_path", "label", "official_split", "reason", "image_sha256", "pixel_sha256", "near_group"]
    ledger[columns].to_csv(output / "image-ledger.csv", index=False)
    reasons = [
        "NEAR_DUPLICATE_LABEL_CONFLICT",
        "TRAIN_TEST_DUPLICATE_OVERLAP",
        "EXACT_PIXEL_DUPLICATE",
        "LOW_RESOLUTION",
        "INVALID_IMAGE",
    ]
    distribution = []
    for label in SKIN22_CLASSES:
        rows = ledger[ledger.label == label]
        counts = rows.reason.value_counts().to_dict()
        splits = prepared[prepared.label == label].split.value_counts().to_dict()
        distribution.append(
            {
                "class": label,
                "original": len(rows),
                "retained": counts.get("RETAINED", 0),
                "excluded": len(rows) - counts.get("RETAINED", 0),
                **{reason: counts.get(reason, 0) for reason in reasons},
                **{split: int(splits.get(split, 0)) for split in ("train", "val", "calibration", "test")},
            }
        )
    pd.DataFrame(distribution).to_csv(output / "class-distribution.csv", index=False)
    duplicate_groups_report = [
        {
            "group": str(group),
            "labels": sorted(sub.label.unique()),
            "official_splits": sorted(sub.official_split.unique()),
            "images": sub.relative_image_path.tolist(),
            "requires_review": True,
        }
        for group, sub in valid[valid.near_group.isin(conflicts | crossed)].groupby("near_group")
    ]
    save(
        output / "duplicate-review.json",
        {"scope": "DHASH_CANDIDATES_NOT_CLINICAL_RELABELING", "groups": duplicate_groups_report},
    )
    leakage = {
        column: int(prepared.groupby(column).split.nunique().gt(1).sum())
        for column in ("image_sha256", "pixel_sha256", "near_group", "group_id")
    }
    if any(leakage.values()):
        raise ValueError("Frozen prepared manifest has cross-split leakage")
    result = {
        "dataset": "SKIN22",
        "dataset_version": VERSION,
        "scope": "SOURCE_TO_FROZEN_MANIFEST_AUDIT",
        "original_images": len(original),
        "retained_images": len(prepared),
        "excluded_images": len(ledger) - len(prepared),
        "primary_exclusion_reasons": {reason: int(ledger.reason.eq(reason).sum()) for reason in reasons},
        "class_distribution": distribution,
        "prepared_cross_split_groups": leakage,
        "raw_conflicting_candidate_groups": len(conflicts),
        "raw_cross_holdout_candidate_groups": len(crossed),
        "patient_independence": "UNVERIFIED_NO_PATIENT_IDS",
        "manual_candidate_review": "PENDING",
        "manifest_sha256": receipt["manifest_sha256"],
        "validation_sha256": file_sha256(dataset / "validation.json"),
        "ledger_sha256": file_sha256(output / "image-ledger.csv"),
        "mapping_sha256": file_sha256(dataset / "class_mapping.json"),
        "provenance_sha256": receipt["provenance_sha256"],
        "rights_status": "DECLARED_CC0_UPSTREAM_EVIDENCE_PENDING_REVIEW",
        "clinical_release": "BLOCKED",
        "test_inference_performed": False,
    }
    save(output / "audit.json", result)
    return result
