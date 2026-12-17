"""Case-level SCIN manifests; augmentation is applied only by the training loader."""

from __future__ import annotations

import ast
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .taxonomy import ALIASES, LABEL_ALIASES, TARGETS, weighted_label


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def image_facts(path: Path) -> dict:
    with Image.open(path) as image:
        image.load()
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        if min(rgb.size) < 96:
            raise ValueError("low_resolution")
        if np.asarray(rgb.convert("L")).std() < 2:
            raise ValueError("blank_image")
        gray = np.asarray(rgb.convert("L").resize((9, 8)))
        return {
            "image_sha256": file_sha256(path),
            "pixel_sha256": hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest(),
            "dhash": int.from_bytes(np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes(), "big"),
        }


def duplicate_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Conservative dHash candidates; require review of candidates, never claim exhaustive detection."""
    frame = frame.reset_index(drop=True).copy()
    parents = list(range(len(frame)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    near_count = 0
    values = frame.dhash.tolist()
    for i, value in enumerate(values):
        for j in range(i):
            if (value ^ values[j]).bit_count() <= 2:
                parents[find(i)] = find(j)
                near_count += 1
    frame["near_group"] = [str(find(i)) for i in range(len(frame))]
    frame.attrs["near_duplicate_pairs"] = near_count
    return frame


def source_frame(source: Path, minimum: float = 0.7) -> pd.DataFrame:
    cases = pd.read_csv(source / "scin_cases.csv", dtype=str, keep_default_na=False)
    labels = pd.read_csv(source / "scin_labels.csv", dtype=str, keep_default_na=False)
    if cases.case_id.duplicated().any() or labels.case_id.duplicated().any():
        raise ValueError("Duplicate case ID")
    merged = cases.merge(labels, on="case_id", validate="one_to_one", how="outer", indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError("Case/annotation coverage mismatch")
    choices = merged.weighted_skin_condition_label.map(lambda x: weighted_label(x, minimum))
    merged["label"] = choices.map(lambda x: x[0])
    merged["label_status"] = choices.map(lambda x: x[1])
    return merged


def inspect(source: Path, output: Path, *, minimum_cases: int = 30, minimum_weight: float = 0.7) -> dict:
    frame = source_frame(source, minimum_weight)
    primary = source_frame(source, 0.0)
    thresholds = (0.4, 0.5, 0.6, 0.7)
    sensitivity = {
        str(threshold): Counter(weighted_label(cell, threshold)[0] for cell in frame.weighted_skin_condition_label)
        for threshold in thresholds
    }
    inventory = {}
    differential_cases, tied_cases = Counter(), Counter()
    for cell, status in zip(frame.weighted_skin_condition_label, frame.label_status, strict=True):
        # Reuse the production validator; invalid weights never enter the audit counts.
        if status not in {"accepted", "ambiguous_label", "outside_taxonomy"}:
            continue
        weights = ast.literal_eval(cell)
        maximum = max(weights.values())
        winners = [name for name, weight in weights.items() if weight == maximum]
        differential_cases.update({ALIASES[name.casefold()] for name in weights if name.casefold() in ALIASES})
        if len(winners) > 1:
            tied_cases.update({ALIASES[name.casefold()] for name in winners if name.casefold() in ALIASES})
        for name, weight in weights.items():
            counts = inventory.setdefault(
                name,
                {
                    "differential_cases": 0,
                    "top_including_ties": 0,
                    "strong_weight_cases": 0,
                    "mapped_target": ALIASES.get(name.casefold()),
                },
            )
            counts["differential_cases"] += 1
            counts["top_including_ties"] += weight == maximum
            counts["strong_weight_cases"] += weight >= minimum_weight
    rows = []
    for label in TARGETS:
        accepted = frame[frame.label == label]
        rows.append(
            {
                "class": label,
                "aliases": LABEL_ALIASES[label],
                "primary_cases": int((primary.label == label).sum()),
                "differential_cases": differential_cases[label],
                "tied_top_cases": tied_cases[label],
                "unique_top_at_threshold": {key: counts[label] for key, counts in sensitivity.items()},
                "eligible_label_cases": len(accepted),
                "image_paths": int(accepted[[f"image_{i}_path" for i in (1, 2, 3)]].ne("").sum().sum()),
                "status": "CANDIDATE" if len(accepted) >= minimum_cases else "INSUFFICIENT_DATA",
            }
        )
    result = {
        "scope": "METADATA_ONLY_NOT_IMAGE_VALIDATION",
        "cases": len(frame),
        "minimum_cases": minimum_cases,
        "minimum_weight": minimum_weight,
        "taxonomy_version": 1,
        "mapping_requires_clinical_review": True,
        "eligibility_scope": "METADATA_FILTER_ONLY_NOT_CLINICAL_SUFFICIENCY",
        "weight_semantics": "Normalized differential-diagnosis weight; not calibrated probability or diagnostic certainty",
        "threshold_sensitivity": {
            key: {
                "eligible_classes": [label for label in TARGETS if counts[label] >= minimum_cases],
                "mapped_unique_top_cases": sum(counts[label] for label in TARGETS),
            }
            for key, counts in sensitivity.items()
        },
        "source_label_inventory": dict(sorted(inventory.items())),
        "classes": rows,
        "label_exclusions": frame.label_status.value_counts().to_dict(),
        "patient_level_independence": "NOT_ESTABLISHED_NO_PATIENT_IDS",
        "source_hashes": {p.name: file_sha256(p) for p in source.glob("*.csv")},
        "license_sha256": file_sha256(source / "LICENSE"),
    }
    save(output, result)
    return result


def assign_splits(frame: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    required = {"case_id", "label", "image_sha256", "pixel_sha256", "near_group"}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Complete case identity, labels and duplicate hashes are required")
    if frame.case_id.astype(str).str.strip().eq("").any() or not set(frame.label).issubset(TARGETS):
        raise ValueError("Invalid case identity or taxonomy")
    parent = {case: case for case in frame.case_id.unique()}

    def find(case):
        while parent[case] != case:
            parent[case] = parent[parent[case]]
            case = parent[case]
        return case

    for column in ("image_sha256", "pixel_sha256", "near_group"):
        for _, group in frame.groupby(column):
            cases = group.case_id.tolist()
            for case in cases[1:]:
                left, right = sorted((find(case), find(cases[0])))
                parent[right] = left
    result = frame.copy()
    result["group_id"] = result.case_id.map(find)
    groups = result.groupby("group_id").label.agg(lambda x: sorted(set(x)))
    conflicts = set(groups[groups.map(len) > 1].index)
    result = result[~result.group_id.isin(conflicts)].copy()
    mapping = {}
    rng = random.Random(seed)
    for label in sorted(result.label.unique()):
        keys = sorted(result[result.label == label].group_id.unique())
        if len(keys) < 10:
            continue
        rng.shuffle(keys)
        n = max(1, len(keys) // 10)
        for i, key in enumerate(keys):
            mapping[key] = "test" if i < n else "calibration" if i < 2 * n else "val" if i < 4 * n else "train"
    result["split"] = result.group_id.map(mapping)
    return result.dropna(subset=["split"])


def prepare(
    source: Path,
    output: Path,
    *,
    minimum_cases: int = 30,
    minimum_weight: float = 0.7,
    download: bool = False,
    max_cases: int | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError("Use a new output directory; never overwrite frozen manifests")
    report = inspect(
        source, output / "label_distribution.json", minimum_cases=minimum_cases, minimum_weight=minimum_weight
    )
    frame = source_frame(source, minimum_weight)
    eligible = {r["class"] for r in report["classes"] if r["status"] == "CANDIDATE"}
    frame = frame[frame.label.isin(eligible)].sort_values("case_id")
    if max_cases is not None:
        frame = frame.groupby("label", group_keys=False).head(max_cases)
    records, failures = [], Counter()
    image_root = (source / "images").resolve()
    for row in frame.to_dict("records"):
        for number in (1, 2, 3):
            key = row[f"image_{number}_path"]
            if not key:
                continue
            if not key.startswith("dataset/images/") or ".." in Path(key).parts:
                raise ValueError("Invalid source key")
            path = (source / key.removeprefix("dataset/")).resolve()
            if not path.is_relative_to(image_root):
                raise ValueError("Source path escape")
            if not path.is_file() and download:
                import requests

                response = requests.get(
                    "https://storage.googleapis.com/dx-scin-public-data/" + key,
                    timeout=60,
                    stream=True,
                    allow_redirects=False,
                )
                if response.status_code == 404:
                    failures["missing_source_images"] += 1
                    response.close()
                    continue
                response.raise_for_status()
                if response.status_code != 200:
                    raise ValueError("Unexpected source response")
                content = bytearray()
                for block in response.iter_content(1024 * 1024):
                    content.extend(block)
                    if len(content) > 30 * 1024 * 1024:
                        raise ValueError("Oversized source image")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            if not path.is_file():
                failures["missing_images"] += 1
                continue
            try:
                records.append(
                    {
                        "case_id": row["case_id"],
                        "label": row["label"],
                        "image_path": str(path),
                        **image_facts(path),
                        "skin_tone": row.get("fitzpatrick_skin_type", ""),
                        "source_key": key,
                    }
                )
            except ValueError as exc:
                failures[str(exc)] += 1
            except (OSError, Image.DecompressionBombError):
                failures["corrupt_images"] += 1
    if not records:
        save(output / "validation.json", {"status": "BLOCKED", "failures": dict(failures)})
        raise ValueError("No validated images; metadata is not a training dataset")
    original = duplicate_groups(pd.DataFrame(records))
    near_count = original.attrs["near_duplicate_pairs"]
    manifest = assign_splits(original)
    eligible = {
        label
        for label, sub in manifest.groupby("label")
        if sub.case_id.nunique() >= minimum_cases and set(sub.split) == {"train", "val", "calibration", "test"}
    }
    manifest = manifest[manifest.label.isin(eligible)].drop_duplicates("pixel_sha256")
    eligible = {
        label
        for label, sub in manifest.groupby("label")
        if sub.case_id.nunique() >= minimum_cases
        and set(sub.split) == {"train", "val", "calibration", "test"}
        and len(sub[sub.split == "calibration"]) >= 2
    }
    manifest = manifest[manifest.label.isin(eligible)]
    manifest.to_csv(output / "manifest.csv", index=False)
    receipt = {
        "status": "VALIDATED" if len(eligible) >= 2 else "BLOCKED",
        "dataset": "SCIN",
        "seed": 42,
        "classes": [x for x in TARGETS if x in eligible],
        "images": len(manifest),
        "cases": int(manifest.case_id.nunique()),
        "near_duplicate_pairs": near_count,
        "discarded_conflict_or_insufficient_images": len(original) - len(manifest),
        "failures": dict(failures),
        "manifest_sha256": file_sha256(output / "manifest.csv"),
        "split_cases": manifest.groupby("split").case_id.nunique().to_dict(),
        "minimum_cases": minimum_cases,
        "max_cases": max_cases,
        "research_only": True,
        "test_consumed": False,
        "taxonomy_reviewed": False,
        "source_hashes": report["source_hashes"],
        "license_sha256": report["license_sha256"],
    }
    receipt["class_distribution"] = [
        {"class": label, "split": split, "cases": int(sub.case_id.nunique()), "images": len(sub)}
        for (label, split), sub in manifest.groupby(["label", "split"])
    ]
    receipt["unsupported_classes"] = [label for label in TARGETS if label not in eligible]
    save(output / "validation.json", receipt)
    return receipt


def validate_manifest(dataset: Path) -> tuple[pd.DataFrame, dict]:
    receipt = json.loads((dataset / "validation.json").read_text(encoding="utf-8"))
    if receipt["status"] != "VALIDATED" or file_sha256(dataset / "manifest.csv") != receipt["manifest_sha256"]:
        raise ValueError("Dataset is not validated or manifest was modified")
    frame = pd.read_csv(dataset / "manifest.csv", dtype={"patient_id": str, "case_id": str, "group_id": str})
    if set(frame.label) != set(receipt["classes"]):
        raise ValueError("Class mapping changed")
    if receipt.get("schema_version") == 3:
        from .taxonomy import validate_taxonomy

        validate_taxonomy(receipt["classes"], receipt["dataset"])
        provenance = Path(receipt["provenance_path"])
        if file_sha256(provenance / "provenance.json") != receipt["provenance_sha256"]:
            raise ValueError("Dataset provenance changed")
        source_receipt = json.loads((provenance / "provenance.json").read_text(encoding="utf-8"))
        if file_sha256(provenance / "kaggle-metadata.json") != source_receipt["metadata_sha256"]:
            raise ValueError("Source metadata changed")
        if (
            receipt.get("patient_ids_available")
            and file_sha256(Path(receipt["source_root"]) / "patients.csv") != receipt["patient_mapping_sha256"]
        ):
            raise ValueError("Patient identity mapping changed")
        if file_sha256(dataset / "class_mapping.json") != receipt["mapping_sha256"]:
            raise ValueError("Class mapping changed")
        if (
            not frame.loc[frame.official_split == "TEST", "split"].eq("test").all()
            or frame.loc[frame.official_split == "TRAIN", "split"].eq("test").any()
        ):
            raise ValueError("Official holdout was altered")
        if "patient_id" in frame and frame.groupby("patient_id").split.nunique().gt(1).any():
            raise ValueError("Cross-split patient leakage")
    elif receipt.get("schema_version") == 2:
        from .passion import access_receipt
        from .taxonomy import validate_taxonomy

        validate_taxonomy(receipt["classes"], receipt["dataset"])
        source = Path(receipt["source_root"])
        access_receipt(source, receipt["dataset"])
        if file_sha256(source / "access.json") != receipt["access_sha256"]:
            raise ValueError("Dataset access receipt changed")
        for name, digest in receipt["source_hashes"].items():
            if file_sha256(source / name) != digest:
                raise ValueError("Source metadata changed")
        if (
            frame.patient_id.isna().any()
            or frame.patient_id.astype(str).str.strip().eq("").any()
            or frame.groupby("patient_id").split.nunique().gt(1).any()
        ):
            raise ValueError("Patient leakage or missing patient identity")
        if (
            set(frame.official_split) - {"TRAIN", "TEST"}
            or not frame.loc[frame.official_split == "TEST", "split"].eq("test").all()
            or frame.loc[frame.official_split == "TRAIN", "split"].eq("test").any()
            or set(frame.loc[frame.split == "test", "patient_id"]) != set(receipt["official_test_subjects"])
        ):
            raise ValueError("Official holdout was altered")
    elif not set(frame.label).issubset(TARGETS):
        raise ValueError("Class mapping changed")
    if len(frame) != receipt["images"] or frame.empty or frame.split.isna().any():
        raise ValueError("Manifest coverage mismatch")
    for _, sub in frame.groupby("label"):
        if set(sub.split) != {"train", "val", "calibration", "test"}:
            raise ValueError("Every active class must occur in all four splits")
    for column in ("case_id", "group_id", "image_sha256", "pixel_sha256", "near_group"):
        if frame.groupby(column).split.nunique().gt(1).any():
            raise ValueError(f"Cross-split leakage: {column}")
    for row in frame.itertuples():
        if file_sha256(row.image_path) != row.image_sha256:
            raise ValueError("Image bytes changed after validation")
    return frame, receipt
