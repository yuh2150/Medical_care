"""Independent SCIN research workflow. Never promotes a model or modifies legacy data."""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from medical_ai.ml.infrastructure.efficientnet import EfficientNetSkin
from medical_ai.ml.reliability.calibration import calibration_metrics
from medical_ai.ml.reliability.dataset_audit import file_sha256
from medical_ai.ml.reliability.evaluation import evaluate_classification
from scripts.evaluate_skin_v2 import save

SOURCE = Path("artifacts/scin/source")
NORMALIZATION = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def weighted_label(cell: str, minimum: float = 0.7) -> str | None:
    try:
        weights = ast.literal_eval(cell)
        if not isinstance(weights, dict) or not weights:
            return None
        if any(not isinstance(k, str) or not isinstance(v, (float, int))
               or not math.isfinite(v) or v < 0 for k, v in weights.items()):
            return None
        ranked = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
        if not 0.95 <= sum(weights.values()) <= 1.05:
            return None
        if ranked[0][1] < minimum or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
            return None
        return ranked[0][0]
    except (ValueError, SyntaxError, TypeError):
        return None


def source_frame(source: Path) -> pd.DataFrame:
    cases = pd.read_csv(source / "scin_cases.csv", dtype=str, keep_default_na=False)
    labels = pd.read_csv(source / "scin_labels.csv", dtype=str, keep_default_na=False)
    if cases.case_id.duplicated().any() or labels.case_id.duplicated().any():
        raise ValueError("Duplicate case IDs in source metadata")
    merged = cases.merge(labels, on="case_id", validate="one_to_one", how="outer", indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError("Source case/label coverage mismatch")
    return merged


def inspect(source: Path, output: Path) -> None:
    frame = source_frame(source)
    primary = frame.weighted_skin_condition_label.map(lambda x: weighted_label(x, 0.0))
    strong = frame.weighted_skin_condition_label.map(weighted_label)
    rows = []
    for label, count in primary.value_counts().items():
        subset = frame[primary == label]
        rows.append({"label": label, "primary_cases": int(count),
                     "images": int(subset[[f"image_{i}_path" for i in (1, 2, 3)]].ne("").sum().sum()),
                     "dominant_weight_ge_0_7_cases": int((strong == label).sum())})
    save(output, {"scope": "metadata only; image integrity not yet verified", "cases": len(frame),
                  "image_paths": int(frame[[f"image_{i}_path" for i in (1, 2, 3)]].ne("").sum().sum()),
                  "source_sha256": {p.name: file_sha256(p) for p in source.iterdir() if p.is_file()},
                  "dermatologist_label_distribution": rows,
                  "excluded_or_ambiguous_at_weight_0_7": int(strong.isna().sum()),
                  "self_reported_categories_not_disease_targets": frame.related_category.value_counts().to_dict(),
                  "skin_tone": frame.fitzpatrick_skin_type.value_counts().to_dict(),
                  "age_group": frame.age_group.value_counts().to_dict(),
                  "sex_at_birth": frame.sex_at_birth.value_counts().to_dict(),
                  "taxonomy_release": "NOT_APPROVED", "patient_ids_available": False})


def assign_splits(frame: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Union exact bytes/pixels across cases BEFORE stratified case-group splitting."""
    parent = {value: value for value in frame.case_id.unique()}

    def find(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    for column in ("image_sha256", "pixel_sha256", "near_group"):
        if column not in frame:
            continue
        for _, group in frame.groupby(column):
            cases = group.case_id.tolist()
            for case in cases[1:]:
                parent[find(case)] = find(cases[0])
    result = frame.copy()
    result["group_id"] = result.case_id.map(find)
    groups = result.groupby("group_id").label.agg(lambda values: sorted(set(values)))
    if groups.map(len).gt(1).any():
        raise ValueError("Duplicate cluster has conflicting labels; review before splitting")
    mapping = {}
    rng = random.Random(seed)
    for label in sorted(result.label.unique()):
        keys = sorted(groups[groups.map(lambda values, target=label: values == [target])].index)
        if len(keys) < 10:
            raise ValueError(f"Insufficient independent groups for four splits: {label}")
        rng.shuffle(keys)
        n = max(1, len(keys) // 10)
        for index, key in enumerate(keys):
            mapping[key] = "test" if index < n else "calibration" if index < 2*n else "val" if index < 4*n else "train"
    result["split"] = result.group_id.map(mapping)
    return result


def prepare(args) -> None:
    frame = source_frame(args.source)
    frame["label"] = frame.weighted_skin_condition_label.map(weighted_label)
    chosen = []
    for label in args.classes:
        available = frame[frame.label == label].sort_values("case_id")
        if len(available) < args.cases_per_class:
            raise ValueError(f"Insufficient dominant-label cases: {label}")
        chosen.append(available.sample(args.cases_per_class, random_state=42))
    selected = pd.concat(chosen)
    args.output.mkdir(parents=True, exist_ok=False)
    raw_root = (args.source / "images").resolve()
    raw_root.mkdir(exist_ok=True)
    records = []
    for row in selected.to_dict("records"):
        for number in (1, 2, 3):
            relative = row[f"image_{number}_path"]
            if not relative:
                continue
            # All downloads constrained to the official public images prefix.
            if not relative.startswith("dataset/images/") or ".." in Path(relative).parts:
                raise ValueError("Invalid source image key")
            path = (args.source / relative.removeprefix("dataset/")).resolve()
            if not path.is_relative_to(raw_root):
                raise ValueError("Image path escapes source")
            records.append({"case_id": row["case_id"], "label": row["label"], "source_dataset": "SCIN",
                            "source_key": relative, "image_path": str(path), "image_id": Path(relative).stem,
                            "annotation": row["weighted_skin_condition_label"],
                            "skin_tone": row["fitzpatrick_skin_type"]})

    def fetch(record):
        path = Path(record["image_path"])
        if not path.is_file():
            if not args.download:
                raise FileNotFoundError(path)
            import requests

            response = requests.get("https://storage.googleapis.com/dx-scin-public-data/"
                                    + record["source_key"], timeout=60)
            response.raise_for_status()
            if len(response.content) > 30 * 1024 * 1024:
                raise ValueError("Oversized source image")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        with Image.open(path) as image:
            image.load()
            rgb = image.convert("RGB")
            record["pixel_sha256"] = sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            pixels = np.asarray(rgb.convert("L").resize((9, 8)))
            record["dhash"] = int.from_bytes(np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes(), "big")
        record["image_sha256"] = file_sha256(path)
        return record

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, records))
    from scripts.validate_skin_v2 import near_pairs

    pairs = near_pairs([r["dhash"] for r in records], [r["case_id"] for r in records])
    # Conservatively co-locate candidate near duplicates; no deletion or invented labels.
    parent = list(range(len(records)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right, _ in pairs:
        parent[find(right)] = find(left)
    for index, record in enumerate(records):
        record["near_group"] = find(index)
    manifest = assign_splits(pd.DataFrame(records))
    manifest.to_csv(args.output / "manifest.csv", index=False)
    save(args.output / "provenance.json", {"seed": 42, "scope": "BOUNDED_RESEARCH_SUBSET",
                                           "classes": args.classes, "cases": int(manifest.case_id.nunique()),
                                           "images": len(manifest), "near_pairs_grouped": len(pairs),
                                           "label_policy": "unique highest dermatologist differential weight >=0.7",
                                           "source_sha256": {p.name: file_sha256(p) for p in args.source.glob('*.csv')},
                                           "license_sha256": file_sha256(args.source / 'LICENSE'),
                                           "manifest_sha256": file_sha256(args.output / "manifest.csv"),
                                           "split_cases": manifest.groupby('split').case_id.nunique().to_dict(),
                                           "final_test_used": False})


def transform():
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize(**NORMALIZATION)])


class Images(Dataset):
    def __init__(self, frame, labels, augment=False):
        self.rows, self.labels = frame.to_dict("records"), labels
        self.transform = transform()
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["image_path"]) as image:
            image = image.convert("RGB")
            if self.augment and random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            tensor = self.transform(image)
        return tensor, self.labels.index(row["label"])


def train(args):
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    manifest_path = args.dataset / "manifest.csv"
    frame = pd.read_csv(manifest_path, dtype={"case_id": str})
    receipt = json.loads((args.dataset / "provenance.json").read_text())
    if file_sha256(manifest_path) != receipt["manifest_sha256"]:
        raise ValueError("Dataset changed after preparation")
    if frame.groupby("group_id").split.nunique().gt(1).any():
        raise ValueError("Group leakage")
    for column in ("case_id", "image_sha256", "pixel_sha256", "near_group"):
        if frame.groupby(column).split.nunique().gt(1).any():
            raise ValueError(f"Cross-split leakage: {column}")
    for row in frame.itertuples():
        if file_sha256(row.image_path) != row.image_sha256:
            raise ValueError("Image checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    labels = sorted(frame.label.unique())
    model = EfficientNetSkin(len(labels), pretrained=True)
    initial_backbone = sha256(b"".join(v.numpy().tobytes() for v in model.backbone.state_dict().values())).hexdigest()
    # Bounded CPU smoke: frozen ImageNet backbone, train head only; never call this full fine-tuning.
    model.backbone.requires_grad_(False)
    model.eval()
    model.head.train()
    loader = DataLoader(Images(frame[frame.split == "train"], labels, augment=True), batch_size=4, shuffle=True)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    history, steps = [], 0
    started = time.perf_counter()
    for tensors, targets in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(tensors), targets)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        steps += 1
        print(f"smoke step {steps}/{args.max_batches}: loss={history[-1]:.5f}", flush=True)
        if steps >= args.max_batches:
            break
    model.eval()
    val = DataLoader(Images(frame[frame.split == "val"], labels), batch_size=4)
    logits, targets = [], []
    with torch.inference_mode():
        for tensors, target in val:
            logits.extend(model(tensors).numpy())
            targets.extend(target.numpy())
    checkpoint = args.output / "model.pt"
    torch.save({"model_state_dict": model.state_dict(), "classes": labels}, checkpoint)
    save(args.output / "metadata.json", {"schema_version": 1, "architecture": "efficientnet_b0",
                                         "class_labels": labels, "image_size": [224, 224],
                                         "normalization": NORMALIZATION, "release_status": "RESEARCH_ONLY",
                                         "checkpoint_sha256": file_sha256(checkpoint)})
    save(args.output / "training.json", {"execution": "REAL_BOUNDED_HEAD_TRAINING", "device": "cpu",
                                         "pretrained": "timm EfficientNet-B0 generic ImageNet",
                                         "initial_backbone_sha256": initial_backbone,
                                         "steps": steps, "losses": history,
                                         "seconds": time.perf_counter() - started,
                                         "manifest_sha256": receipt["manifest_sha256"],
                                         "validation_accuracy": float((np.argmax(logits, axis=1) == targets).mean()),
                                         "calibration_used": False, "test_used": False,
                                         "release": "BLOCKED: smoke run is not model qualification"})
    logits, targets = np.asarray(logits), np.asarray(targets)
    np.savez_compressed(args.output / "validation_predictions.npz", logits=logits, labels=targets)
    save(args.output / "validation_metrics.json", {
        "scope": "small smoke validation cohort; not final test or model qualification",
        "samples": len(targets), "case_count": int(frame[frame.split == "val"].case_id.nunique()),
        "accuracy": float((logits.argmax(1) == targets).mean()),
        **evaluate_classification(logits, targets), "uncalibrated": calibration_metrics(logits, targets),
        "classification_report": classification_report(targets, logits.argmax(1), target_names=labels,
                                                         output_dict=True, zero_division=0),
        "top3_accuracy": None if len(labels) < 3 else float(np.mean([
            target in np.argsort(value)[-3:] for value, target in zip(logits, targets, strict=True)])),
        "top3_note": "not meaningful for two-class smoke model", "test_used": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("inspect")
    audit.add_argument("--source", type=Path, default=SOURCE)
    audit.add_argument("--output", type=Path, required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=SOURCE)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--classes", nargs="+", required=True)
    prep.add_argument("--cases-per-class", type=int, default=16)
    prep.add_argument("--download", action="store_true")
    training = sub.add_parser("smoke-train")
    training.add_argument("--dataset", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--max-batches", type=int, default=4)
    args = parser.parse_args()
    if args.command == "inspect":
        inspect(args.source, args.output)
    elif args.command == "prepare":
        if not 10 <= args.cases_per_class <= 100 or len(set(args.classes)) != len(args.classes) or len(args.classes) < 2:
            parser.error("Research preparation requires 2+ unique classes and 10..100 cases per class")
        prepare(args)
    else:
        if not 1 <= args.max_batches <= 20:
            parser.error("CPU smoke training requires 1..20 batches")
        train(args)


if __name__ == "__main__":
    main()
