"""Native multi-class biomedical relation experiment with source markers, eligible-only training and DEV PR selection."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from medical_ai.knowledge_graph.application.relation_development import contextual_pairs, exact_threshold
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.project_status import record_task

ROOT = Path(__file__).resolve().parents[1]


def main():
    import torch
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
        set_seed,
    )

    torch.set_num_threads(4)
    set_seed(42)
    output = ROOT / "artifacts/models/relation_context_classifier" / uuid4().hex
    output.mkdir(parents=True)
    sources = [Path(__file__), ROOT / "src/medical_ai/knowledge_graph/application/relation_development.py"]
    source_hashes = {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources}
    for p in sources:
        (output / p.name).write_bytes(p.read_bytes())
    data = ROOT / "artifacts/benchmarks/fresh/biored"
    frozen = json.loads((data / "frozen-manifest.json").read_text())
    docs = {}
    for split, name in (("training", "relation-training.json"), ("development", "relation-development.json")):
        raw = (data / name).read_bytes()
        if sha256(raw).hexdigest() != frozen["files"][name]:
            raise ValueError("Frozen public train/development data changed")
        docs[split] = json.loads(raw)
    assert not {d["document_id"] for d in docs["training"]} & {d["document_id"] for d in docs["development"]}
    rows = {s: [r for d in values for r in contextual_pairs(d)] for s, values in docs.items()}
    criteria = [
        "Source-preserving marked contexts and native label distinctions",
        "Training excludes unsupported local-span positives without relabelling gold",
        "Epoch and exact PR threshold selected on development only; no consumed holdout read or automatic promotion",
    ]
    record_task("kg_contextual_relation_training", "IN_PROGRESS", acceptance=criteria)
    model_id = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    revision = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    markers = ["[CHEMICAL]", "[/CHEMICAL]", "[DISEASE]", "[/DISEASE]"]
    tokenizer.add_special_tokens({"additional_special_tokens": markers})
    label_names = ["NONE", "Association", "Positive_Correlation", "Negative_Correlation", "OTHER"]
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, revision=revision, num_labels=len(label_names), local_files_only=True
    )
    model.resize_token_embeddings(len(tokenizer))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    features = {}
    eligible = {}
    marker_ids = set(tokenizer.convert_tokens_to_ids(markers))
    for split, values in rows.items():
        features[split] = []
        eligible[split] = []
        for row in values:
            text = row["windows"][0]["marked_text"] if row["windows"] else "NO_EXPLICIT_RELATION_EVIDENCE"
            encoded = tokenizer(text, truncation=True, max_length=512)
            valid = row["eligible_span"] and marker_ids.issubset(encoded["input_ids"])
            eligible[split].append(bool(valid))
            features[split].append(encoded)
            row["eligible_span"] = bool(valid)
    train_features = []
    labels = []
    ambiguous = 0
    for row, encoded, valid in zip(rows["training"], features["training"], eligible["training"], strict=True):
        if not valid:
            continue
        native = row["source_relation_types"]
        if len(native) > 1:
            ambiguous += 1
            continue
        label = label_names.index(native[0]) if native and native[0] in label_names else 4 if native else 0
        labels.append(label)
        train_features.append({**encoded, "labels": label})
    counts = Counter(labels)
    weights = torch.tensor(
        [(counts[0] / max(1, counts[i])) ** 0.5 if counts[i] else 1 for i in range(5)], device=device
    )
    loader = DataLoader(train_features, batch_size=8, shuffle=True, collate_fn=DataCollatorWithPadding(tokenizer))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(len(loader) * 3 * 0.1), num_training_steps=len(loader) * 3
    )
    history = []
    best = -1
    for epoch in range(3):
        model.train()
        loss_sum = 0.0
        for index, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            target = batch.pop("labels")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), target, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
            if index % 100 == 0:
                print(f"Context relation epoch {epoch + 1} batch {index}/{len(loader)}", flush=True)
        model.eval()
        probabilities = []
        with torch.inference_mode():
            for start in range(0, len(features["development"]), 16):
                batch = DataCollatorWithPadding(tokenizer)(features["development"][start : start + 16])
                logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
                probabilities += logits.softmax(-1)[:, 1].cpu().tolist()
        selected, gate = exact_threshold(rows["development"], probabilities)
        history.append({"epoch": epoch + 1, "loss_sum": loss_sum, "selected": selected, "precision_gate": gate})
        (output / "history.json").write_text(json.dumps(history, indent=2))
        if selected["f1"] > best:
            best = selected["f1"]
            model.save_pretrained(output / "best", safe_serialization=True)
            tokenizer.save_pretrained(output / "best")
            (output / "selected.json").write_text(json.dumps(selected, indent=2))
            (output / "development-predictions.json").write_text(
                json.dumps([{**r, "probability": p} for r, p in zip(rows["development"], probabilities, strict=True)])
            )
        print(json.dumps(history[-1]), flush=True)
    if any(sha256(p.read_bytes()).hexdigest() != source_hashes[p.relative_to(ROOT).as_posix()] for p in sources):
        raise RuntimeError("Experiment source changed during training; result cannot claim this pinned configuration")
    report = {
        "model": model_id,
        "revision": revision,
        "licence": "MIT",
        "source_hashes": source_hashes,
        "history": history,
        "selected": json.loads((output / "selected.json").read_text()),
        "training_pairs": len(train_features),
        "native_training_distribution": {label_names[k]: v for k, v in counts.items()},
        "ambiguous_native_pairs_excluded": ambiguous,
        "development_pairs": len(rows["development"]),
        "development_positive_eligible": sum(r["target"] and r["eligible_span"] for r in rows["development"]),
        "labels": label_names,
        "loss": "sqrt-balanced native multiclass cross entropy",
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 2e-5,
        "seed": 42,
        "checkpoint": str((output / "best").relative_to(ROOT)),
        "checkpoint_files": {p.name: sha256(p.read_bytes()).hexdigest() for p in (output / "best").iterdir()},
        "holdout_read": False,
        "clinical_approvals": 0,
        "graph_emission_allowed": False,
        "promotion_allowed": False,
        "required_precision": 0.95,
        "reason": "Development experiment; five canonical predicates, clinical review and new independent holdout acceptance still missing",
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2))
    record_task(
        "kg_contextual_relation_training",
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(path.relative_to(ROOT)), str((output / "history.json").relative_to(ROOT))],
        details=report,
    )
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    kg_task(
        "KG-006",
        "BLOCKED",
        evidence=[str(path.relative_to(ROOT)), *state["tasks"]["KG-006"]["evidence"]],
        details=report,
        blockers=[
            "Native contextual model development measured; canonical precision/clinical review/new independent evaluation not satisfied."
        ],
    )
    update_graph_checkpoint(contextual_relation_classifier=str(path.relative_to(ROOT)))
    print(json.dumps({"result": str(path), "selected": report["selected"]}), flush=True)


if __name__ == "__main__":
    main()
