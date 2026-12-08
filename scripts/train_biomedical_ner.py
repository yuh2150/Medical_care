"""Train an English disease-family specialist using public human annotations; never uses the sealed holdout."""

import json
import math
import random
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from scripts.project_status import record_task


def main():
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    from medical_ai.knowledge_graph.infrastructure.biomedical_ner import BiomedicalTokenNer

    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    data_root = Path("artifacts/benchmarks/fresh/biored")
    manifest = json.loads((data_root / "frozen-manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if sha256((data_root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen development data changed")
    model_id = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    revision = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
    info = HfApi().model_info(model_id, revision=revision)
    if info.card_data.license != "mit":
        raise PermissionError("Backbone reuse rights not verified")
    base_path = snapshot_download(
        model_id, revision=revision, allow_patterns=["*.json", "*.txt", "*.bin", "LICENSE.md", "README.md"]
    )
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(
        base_path,
        num_labels=3,
        id2label={0: "O", 1: "B-Disease", 2: "I-Disease"},
        label2id={"O": 0, "B-Disease": 1, "I-Disease": 2},
        local_files_only=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    train_docs = json.loads((data_root / "training.json").read_text(encoding="utf-8"))
    dev_docs = json.loads((data_root / "development.json").read_text(encoding="utf-8"))
    features = []
    for document in train_docs:
        mentions = [m for m in document["mentions"] if m["native_type"] == "DiseaseOrPhenotypicFeature"]
        encoded = tokenizer(
            document["text"],
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            truncation=True,
            max_length=256,
            stride=64,
            padding="max_length",
        )
        for index, offsets in enumerate(encoded["offset_mapping"]):
            labels = []
            previous = None
            for start, end in offsets:
                if start == end:
                    labels.append(-100)
                    previous = None
                    continue
                owners = [m for m in mentions if m["start"] <= start < end <= m["end"]]
                owner = max(owners, key=lambda m: m["end"] - m["start"]) if owners else None
                identity = (owner["start"], owner["end"]) if owner else None
                labels.append(0 if owner is None else (2 if previous == identity else 1))
                previous = identity
            features.append(
                {
                    **{
                        key: values[index]
                        for key, values in encoded.items()
                        if key in {"input_ids", "attention_mask", "token_type_ids"}
                    },
                    "labels": labels,
                }
            )
    output = Path("artifacts/models/medical_ner") / uuid4().hex
    best_path = output / "best"
    output.mkdir(parents=True)
    tokenizer.save_pretrained(best_path)
    criteria = [
        "Only public training/development labels used",
        "Best checkpoint selected by development exact-span F1",
        "No dermatology training, source approval or holdout tuning",
    ]
    record_task("kg_ner_domain_training", "IN_PROGRESS", acceptance=criteria)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = math.ceil(len(features) / 16) * 3
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    best, history = -1, []
    for epoch in range(3):
        model.train()
        order = list(range(len(features)))
        random.Random(42 + epoch).shuffle(order)
        loss_sum = 0
        for begin in range(0, len(order), 16):
            batch = [features[i] for i in order[begin : begin + 16]]
            batch = {key: torch.tensor([item[key] for item in batch], device=device) for key in batch[0]}
            optimizer.zero_grad(set_to_none=True)
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = model(**batch).loss
            else:
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
        model.eval()
        evaluator = BiomedicalTokenNer(str(best_path), revision="development-in-memory", device=device)
        evaluator._model, evaluator._tokenizer = model, tokenizer
        true = predicted = gold = 0
        for document in dev_docs:
            found = {(m.start, m.end) for m in evaluator.extract(document["text"])}
            expected = {
                (m["start"], m["end"]) for m in document["mentions"] if m["native_type"] == "DiseaseOrPhenotypicFeature"
            }
            true += len(found & expected)
            predicted += len(found)
            gold += len(expected)
        f1 = 2 * true / max(1, predicted + gold)
        history.append(
            {
                "epoch": epoch + 1,
                "loss_sum": loss_sum,
                "development_f1": f1,
                "true_positive": true,
                "predicted": predicted,
                "gold": gold,
            }
        )
        if f1 > best:
            best = f1
            model.save_pretrained(best_path, safe_serialization=True)
        (output / "training-history.json").write_text(json.dumps(history, indent=2))
        print(json.dumps(history[-1]), flush=True)
    result = {
        "backbone": model_id,
        "backbone_revision": revision,
        "backbone_license": "MIT",
        "best_development_f1": best,
        "checkpoint": str(best_path),
        "training_documents": len(train_docs),
        "development_documents": len(dev_docs),
        "training_windows": len(features),
        "history": history,
        "holdout_used": False,
        "clinical_approvals": 0,
        "native_label": "DiseaseOrPhenotypicFeature; not seven-type medical approval",
        "seed": 42,
        "data_manifest_sha256": sha256((data_root / "frozen-manifest.json").read_bytes()).hexdigest(),
        "checkpoint_files": {p.name: sha256(p.read_bytes()).hexdigest() for p in best_path.iterdir() if p.is_file()},
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2))
    record_task(
        "kg_ner_domain_training",
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(path), str(output / "training-history.json")],
        details={key: value for key, value in result.items() if key != "checkpoint_files"},
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
