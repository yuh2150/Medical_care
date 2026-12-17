"""Licensed local datasets, official PASSION holdout and a normalized extension contract."""

from __future__ import annotations

import json
import random
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .data import duplicate_groups, file_sha256, image_facts, save
from .taxonomy import PASSION_CLASSES, PASSION_MAPPING, validate_taxonomy

LICENSES = {
    "PASSION": "PASSION_DATA_USE_PUBLIC_LICENSE",
    "DermaCon-IN": "CC-BY-NC-SA-4.0",
    "SkinDisNet": "CC-BY-NC-4.0",
    "SCIN": "SCIN_DATA_USE_LICENSE",
}


def download_metadata(output: Path) -> dict:
    """Public metadata only. Image access still requires the publisher's application process."""
    import requests

    if output.exists():
        raise FileExistsError("Keep source versions immutable")
    revision = "c510ffa05a0b3b0b477907352149c00535951f61"
    license_revision = "872116292b17374ecdc6bb7417e9361aaee9dadf"
    urls = {
        name: f"https://raw.githubusercontent.com/Digital-Dermatology/PASSION_project/{revision}/MICCAI_2024/{name}"
        for name in ("label.csv", "PASSION_split.csv")
    }
    urls["LICENSE.md"] = (
        f"https://raw.githubusercontent.com/Digital-Dermatology/PASSION-Evaluation/{license_revision}/LICENSE.md"
    )
    contents = {}
    for name, url in urls.items():
        response = requests.get(url, timeout=20, allow_redirects=False)
        response.raise_for_status()
        if response.status_code != 200 or len(response.content) > 5 * 1024**2:
            raise ValueError("Unexpected public metadata response")
        contents[name] = response.content
    output.mkdir(parents=True)
    for name, content in contents.items():
        (output / name).write_bytes(content)
    receipt = {
        "dataset": "PASSION",
        "dataset_version": revision,
        "license_id": LICENSES["PASSION"],
        "license_sha256": file_sha256(output / "LICENSE.md"),
        "access_granted": False,
        "terms_accepted": False,
        "purpose": "noncommercial_research",
        "grant_reference": "",
        "reviewed_by": "",
        "taxonomy_reviewed": False,
    }
    save(output / "access.template.json", receipt)
    provenance = {
        "status": "PUBLIC_METADATA_ONLY_IMAGES_ACCESS_REQUIRED",
        "version": revision,
        "source_urls": urls,
        "hashes": {name: file_sha256(output / name) for name in urls},
        "image_access_url": "https://passionderm.github.io/",
    }
    save(output / "provenance.json", provenance)
    return provenance


def access_receipt(source: Path, dataset: str) -> dict:
    """Operator attestation records access; it is not a replacement for publisher permission."""
    receipt = json.loads((source / "access.json").read_text(encoding="utf-8"))
    if (
        receipt.get("dataset") != dataset
        or receipt.get("license_id") != LICENSES[dataset]
        or receipt.get("access_granted") is not True
        or receipt.get("terms_accepted") is not True
        or receipt.get("purpose") != "noncommercial_research"
        or not receipt.get("grant_reference")
        or not receipt.get("reviewed_by")
        or not receipt.get("dataset_version")
        or receipt.get("license_sha256") != file_sha256(source / "LICENSE.md")
    ):
        raise PermissionError("Dataset access/license has not been verified")
    return receipt


def acquire_archive(archive: Path, source: Path, destination: Path, dataset: str = "PASSION") -> dict:
    """Import an operator-downloaded authorized archive; never bypass publisher access controls."""
    access = access_receipt(source, dataset)
    if destination.exists():
        raise FileExistsError("Never overwrite raw datasets")
    with zipfile.ZipFile(archive) as stream:
        members = stream.infolist()
        if sum(m.file_size for m in members) > 100 * 1024**3 or len(members) > 100000:
            raise ValueError("Archive exceeds import bounds")
        for member in members:
            path = Path(member.filename.replace("\\", "/"))
            if (
                path.is_absolute()
                or ".." in path.parts
                or ":" in str(path)
                or (member.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("Unsafe archive entry")
            if not member.is_dir() and path.suffix.lower() not in {
                ".jpg",
                ".jpeg",
                ".png",
                ".csv",
                ".json",
                ".txt",
                ".md",
            }:
                raise ValueError("Unsupported dataset archive member")
        destination.mkdir(parents=True)
        for member in members:
            target = destination / member.filename.replace("\\", "/")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    result = {
        "dataset": dataset,
        "archive_sha256": file_sha256(archive),
        "dataset_version": access["dataset_version"],
        "status": "IMPORTED_NOT_VALIDATED",
        "files": len(members),
    }
    save(destination / "acquisition.json", result)
    return result


def metadata(source: Path) -> tuple[pd.DataFrame, dict]:
    labels = pd.read_csv(source / "label.csv", dtype=str, keep_default_na=False)
    splits = pd.read_csv(source / "PASSION_split.csv", dtype=str, keep_default_na=False)
    required = {"subject_id", "conditions_PASSION", "impetig", "age", "fitzpatrick", "country"}
    if not required.issubset(labels) or not {"subject_id", "Split"}.issubset(splits):
        raise ValueError("Official PASSION metadata columns missing")
    for frame in (labels, splits):
        if frame.subject_id.duplicated().any() or not frame.subject_id.str.fullmatch(r"[A-Za-z0-9.-]+").all():
            raise ValueError("Missing/duplicate/invalid patient identity")
    if not set(splits.Split).issubset({"TRAIN", "TEST"}):
        raise ValueError("Unknown official split")
    if not set(labels.conditions_PASSION).issubset(PASSION_MAPPING):
        raise ValueError("Unknown official PASSION diagnosis group")
    binary = pd.to_numeric(labels.impetig.replace("", np.nan), errors="raise")
    if not binary.dropna().isin([0, 1]).all():
        raise ValueError("Impetiginized must be 0, 1 or missing")
    labels["impetiginized"] = binary
    labels["label"] = labels.conditions_PASSION.map(PASSION_MAPPING)
    joined = labels.merge(splits, on="subject_id", how="left", validate="one_to_one")
    if joined.Split.isna().any():
        raise ValueError("Labeled patients absent from official split")
    report = {
        "scope": "METADATA_ONLY_NOT_IMAGE_VALIDATION",
        "dataset": "PASSION",
        "classes": list(PASSION_CLASSES),
        "patients": len(labels),
        "split_subjects": len(splits),
        "orphan_split_subjects": sorted(set(splits.subject_id) - set(labels.subject_id)),
        "official_test_subjects": sorted(splits.loc[splits.Split == "TEST", "subject_id"]),
        "distribution_before_filtering": joined.groupby(["label", "Split"]).size().unstack(fill_value=0).to_dict(),
        "binary_labels": {
            "positive": int(binary.eq(1).sum()),
            "negative": int(binary.eq(0).sum()),
            "missing": int(binary.isna().sum()),
        },
        "source_hashes": {name: file_sha256(source / name) for name in ("label.csv", "PASSION_split.csv")},
    }
    return joined, report


def split_development(frame: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Patient/duplicate-connected allocation inside development only; test remains immutable."""
    frame = frame.copy()
    parents = {x: x for x in frame.patient_id.unique()}

    def find(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for _, group in frame.groupby("near_group"):
        patients = sorted(group.patient_id.unique())
        for patient in patients[1:]:
            left, right = sorted((find(patient), find(patients[0])))
            parents[right] = left
    frame["group_id"] = frame.patient_id.map(find)
    if frame.groupby("group_id").official_split.nunique().gt(1).any():
        raise ValueError("Duplicate patient cluster crosses official holdout")
    frame["split"] = "test"
    rng = random.Random(seed)
    development = frame[frame.official_split == "TRAIN"]
    # Grouped multi-label patients are stratified by their sorted label signature.
    signatures = development.groupby("group_id").label.agg(lambda x: "|".join(sorted(set(x))))
    allocation = {}
    for signature in sorted(signatures.unique()):
        groups = sorted(signatures[signatures == signature].index)
        if len(groups) < 4:
            raise ValueError("Too few independent development groups for validation/calibration")
        rng.shuffle(groups)
        count = max(1, len(groups) // 8)
        for i, group in enumerate(groups):
            allocation[group] = "calibration" if i < count else "val" if i < 2 * count else "train"
    mask = frame.official_split == "TRAIN"
    frame.loc[mask, "split"] = frame.loc[mask, "group_id"].map(allocation)
    return frame


def prepare(source: Path, output: Path, *, dataset: str = "PASSION", minimum_patients: int = 30) -> dict:
    if minimum_patients < 1:
        raise ValueError("Minimum patients must be positive")
    access = access_receipt(source, dataset)
    if output.exists():
        raise FileExistsError("Use a new immutable dataset output")
    if dataset == "PASSION":
        cases, audit = metadata(source)
        labels = list(PASSION_CLASSES)
        rows = []
        images = (source / "images").resolve()
        for path in sorted(images.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                if not path.resolve().is_relative_to(images):
                    raise ValueError("Image path escapes source")
                patient = path.stem.split("_")[0]
                record = cases[cases.subject_id == patient]
                if len(record) != 1:
                    raise ValueError("Image has no unique patient annotation")
                case = record.iloc[0]
                rows.append(
                    {
                        "patient_id": patient,
                        "case_id": patient,
                        "label": case.label,
                        "official_split": case.Split,
                        "impetiginized": case.impetiginized,
                        "age": case.age,
                        "skin_tone": case.fitzpatrick,
                        "data_source": case.country,
                        "image_path": str(path.resolve()),
                    }
                )
    else:
        # Explicit normalized adapter: no guessed mappings from private/unavailable CSVs.
        specification = json.loads((source / "mapping.json").read_text(encoding="utf-8"))
        if specification.get("reviewed") is not True or not specification.get("reviewed_by"):
            raise PermissionError("Extension taxonomy requires expert review")
        labels = specification["classes"]
        validate_taxonomy(labels, dataset)
        frame = pd.read_csv(source / "metadata.csv", dtype=str, keep_default_na=False)
        required = {"patient_id", "case_id", "label", "image_path", "official_split"}
        if not required.issubset(frame) or frame[list(required)].eq("").any().any():
            raise ValueError("Normalized extension metadata is incomplete")
        if frame[list(required)].map(lambda value: value != value.strip()).any().any():
            raise ValueError("Normalized metadata contains padded identifiers")
        if not set(frame.official_split).issubset({"TRAIN", "TEST"}):
            raise ValueError("Official split must be TRAIN or TEST")
        if not set(frame.label).issubset(labels):
            raise ValueError("Unreviewed extension label")
        rows = frame.to_dict("records")
        for row in rows:
            path = (source / row["image_path"]).resolve()
            if not path.is_relative_to(source.resolve()):
                raise ValueError("Image path escapes dataset")
            row.update(image_path=str(path), impetiginized=float(row.get("impetiginized") or "nan"))
            if not np.isnan(row["impetiginized"]) and row["impetiginized"] not in (0, 1):
                raise ValueError("Binary annotations must be 0, 1 or missing")
        audit = {
            "orphan_split_subjects": [],
            "official_test_subjects": sorted(frame.loc[frame.official_split == "TEST", "patient_id"].unique()),
            "source_hashes": {name: file_sha256(source / name) for name in ("metadata.csv", "mapping.json")},
            "ood_scope_reviewed": specification.get("ood_scope_reviewed") is True,
        }
        cases = frame.rename(columns={"patient_id": "subject_id"})
    annotations = pd.DataFrame(rows)
    if not annotations.empty and annotations.groupby("patient_id").impetiginized.nunique().gt(1).any():
        raise ValueError("Conflicting patient-level binary annotations require review")
    failures, valid = [], []
    for row in rows:
        try:
            valid.append({**row, **image_facts(Path(row["image_path"]))})
        except (OSError, ValueError, Image.DecompressionBombError):
            failures.append({"patient_id": row["patient_id"], "reason": "missing_corrupt_or_low_quality"})
    if not valid:
        save(output / "validation.json", {"status": "BLOCKED", "reason": "No verified images", "failures": failures})
        raise ValueError("No verified dataset images")
    frame = duplicate_groups(pd.DataFrame(valid))
    frame = split_development(frame)
    conflicts = frame.groupby("near_group").label.nunique().gt(1).any()
    missing = set(cases.subject_id) - set(frame.patient_id)
    distribution = [
        {
            "class": label,
            "split": split,
            "images": len(sub),
            "cases": sub.case_id.nunique(),
            "patients": sub.patient_id.nunique(),
        }
        for (label, split), sub in frame.groupby(["label", "split"])
    ]
    eligible = set(frame.label) == set(labels) and all(
        sub.patient_id.nunique() >= minimum_patients and set(sub.split) == {"train", "val", "calibration", "test"}
        for _, sub in frame.groupby("label")
    )
    test_preserved = set(frame.loc[frame.split == "test", "patient_id"]) == set(audit["official_test_subjects"])
    output.mkdir(parents=True)
    frame.to_csv(output / "manifest.csv", index=False)
    receipt = {
        **audit,
        "dataset": dataset,
        "schema_version": 2,
        "classes": labels,
        "status": "VALIDATED"
        if eligible
        and test_preserved
        and not failures
        and not missing
        and not conflicts
        and not audit["orphan_split_subjects"]
        else "BLOCKED",
        "images": len(frame),
        "cases": frame.case_id.nunique(),
        "patients": frame.patient_id.nunique(),
        "manifest_sha256": file_sha256(output / "manifest.csv"),
        "class_distribution": distribution,
        "binary_distribution": [
            {"split": split, "label": int(label), "images": len(sub), "patients": sub.patient_id.nunique()}
            for (split, label), sub in frame.dropna(subset=["impetiginized"]).groupby(["split", "impetiginized"])
        ],
        "missing_patients": sorted(missing),
        "failures": failures,
        "label_conflicts": bool(conflicts),
        "minimum_cases": minimum_patients,
        "max_cases": None,
        "taxonomy_reviewed": access.get("taxonomy_reviewed") is True,
        "license_sha256": file_sha256(source / "LICENSE.md"),
        "access_sha256": file_sha256(source / "access.json"),
        "access_receipt_path": str((source / "access.json").resolve()),
        "dataset_version": access["dataset_version"],
        "source_root": str(source.resolve()),
        "official_test_subjects_preserved": test_preserved,
        "deduplication": "patient-connected dHash candidates; exact same-patient views retained; cross-holdout duplicates block",
        "clinical_release": "BLOCKED",
        "test_consumed": False,
    }
    save(output / "validation.json", receipt)
    return receipt
