"""Native BioRED Association encoder experiment on TRAIN/DEV only; never writes medical assertions."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from medical_ai.knowledge_graph.application.association_model import binary_metrics, pair_observations
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.project_status import record_task


def select_threshold(rows, probabilities):
    trials = []
    for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
        values = [bool(row["eligible_span"] and p >= threshold) for row, p in zip(rows, probabilities, strict=True)]
        trials.append({"threshold": threshold, **binary_metrics([r["target"] for r in rows], values)})
    selected = min(trials, key=lambda r: (-r["f1"], -r["precision"], -r["threshold"]))
    return selected, trials


def main():
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, set_seed

    torch.set_num_threads(4)
    set_seed(42)
    root = Path("artifacts/benchmarks/fresh/biored")
    train_path, dev_path = root / "relation-training.json", root / "relation-development.json"
    training, development = [json.loads(p.read_text(encoding="utf-8")) for p in (train_path, dev_path)]
    assert not {d["document_id"] for d in training} & {d["document_id"] for d in development}
    rows = {
        "training": [r for d in training for r in pair_observations(d)],
        "development": [r for d in development for r in pair_observations(d)],
    }
    output = Path("artifacts/models/relation_encoder") / uuid4().hex
    output.mkdir(parents=True)
    criteria = [
        "Actual encoder training uses only frozen training/development labels",
        "All development P/R/F1 and original cue-filter ceiling reported",
        "No consumed holdout read, no five-predicate approval or automatic graph emission",
    ]
    record_task("kg_relation_encoder_development", "IN_PROGRESS", acceptance=criteria)
    model_id = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    revision = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=2, local_files_only=True
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    collator = DataCollatorWithPadding(tokenizer, return_tensors="pt")
    features = []
    for row in rows["training"]:
        encoded = tokenizer(row["features_text"], truncation=True, max_length=512)
        encoded["labels"] = int(row["target"])
        features.append(encoded)
    loader = DataLoader(features, batch_size=8, shuffle=True, collate_fn=collator)
    labels = Counter(int(r["target"]) for r in rows["training"])
    # Sqrt weighting limits the severe false-positive inflation of inverse-frequency weighting.
    weights = torch.tensor([1, (labels[0] / max(1, labels[1])) ** 0.5], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    best, history = -1, []
    for epoch in range(2):
        model.train()
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            targets = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), targets, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            loss_sum += loss.item()
            if index % 100 == 0:
                print(f"Relation encoder epoch {epoch + 1} batch {index}/{len(loader)}", flush=True)
        model.eval()
        probabilities = []
        with torch.inference_mode():
            for start in range(0, len(rows["development"]), 16):
                batch = tokenizer(
                    [r["features_text"] for r in rows["development"][start : start + 16]],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                probabilities.extend(model(**batch).logits.softmax(-1)[:, 1].cpu().tolist())
        selected, trials = select_threshold(rows["development"], probabilities)
        history.append({"epoch": epoch + 1, "loss_sum": loss_sum, "selected": selected, "trials": trials})
        (output / "history.json").write_text(json.dumps(history, indent=2))
        if selected["f1"] > best:
            best = selected["f1"]
            model.save_pretrained(output / "best", safe_serialization=True)
            tokenizer.save_pretrained(output / "best")
            (output / "development-predictions.json").write_text(
                json.dumps([{**r, "probability": p} for r, p in zip(rows["development"], probabilities, strict=True)])
            )
            (output / "selected.json").write_text(json.dumps(selected, indent=2))
        print(json.dumps(history[-1]), flush=True)
    diagnostics = {
        split: {
            "pairs": len(values),
            "association_gold": sum(r["target"] for r in values),
            "gold_with_eligible_span": sum(r["target"] and r["eligible_span"] for r in values),
            "labels": dict(Counter(label for r in values for label in r["source_relation_types"])),
        }
        for split, values in rows.items()
    }
    selected = json.loads((output / "selected.json").read_text())
    result = {
        "model": model_id,
        "revision": revision,
        "licence": "MIT",
        "history": history,
        "selected": selected,
        "diagnostics": diagnostics,
        "training_document_count": len(training),
        "development_document_count": len(development),
        "training_data_sha256": sha256(train_path.read_bytes()).hexdigest(),
        "development_data_sha256": sha256(dev_path.read_bytes()).hexdigest(),
        "checkpoint_files": {p.name: sha256(p.read_bytes()).hexdigest() for p in (output / "best").iterdir()},
        "checkpoint": str(output / "best"),
        "holdout_read": False,
        "serving_enabled": False,
        "clinical_approvals": 0,
        "independent_quality_gate": {
            "required_precision": 0.95,
            "development_precision": selected["precision"],
            "accepted": False,
            "reason": "Untouched external holdout and five-predicate review still required",
        },
        "interpretation": "Native Association one-v-rest, oracle entities. Document-level labels and closest local spans do not establish clinical evidence entailment.",
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2))
    record_task(
        "kg_relation_encoder_development",
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(path), str(output / "history.json"), str(output / "development-predictions.json")],
        details=result,
    )
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    kg_task(
        "KG-006",
        "BLOCKED",
        evidence=[str(path), *state["tasks"]["KG-006"]["evidence"]],
        details=result,
        blockers=[
            "Encoder development experiment is not independent holdout validation; native Association remains distinct from five canonical clinical predicates and genuine approval."
        ],
    )
    update_graph_checkpoint(relation_encoder_development=str(path))
    print(json.dumps({"result": str(path), "selected": selected, "diagnostics": diagnostics}), flush=True)


if __name__ == "__main__":
    main()
