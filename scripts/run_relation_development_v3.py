"""Controlled TRAIN/DEV representation ablations and error analysis. Never reads a test/holdout member."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from medical_ai.knowledge_graph.application.association_model import pair_observations
from medical_ai.knowledge_graph.application.relation_development import contextual_pairs, exact_threshold
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.project_status import record_task

ROOT = Path(__file__).resolve().parents[1]


def contextual_vectors(rows):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    model_id = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    revision = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=True).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    values = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            # Encode every bounded source window separately; document-level labels are never copied to window gold.
            batch_rows = rows[start : start + 16]
            texts = [w["marked_text"] for r in batch_rows for w in r["windows"]]
            if texts:
                tokens = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                hidden = model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1)
                pooled = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
            position = 0
            for row in batch_rows:
                count = len(row["windows"])
                vector = (
                    pooled[position : position + count].mean(0)
                    if count
                    else np.zeros(model.config.hidden_size, dtype=np.float32)
                )
                values.append(vector)
                position += count
            if start % 256 == 0:
                print(f"Contextual pairs {start}/{len(rows)}", flush=True)
    return np.asarray(values, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "artifacts/benchmarks/fresh/biored")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--lexical-only", action="store_true")
    parser.add_argument("--prior-encoder-dir", type=Path, help="Pinned prior development artifacts for isolated replay")
    parser.add_argument(
        "--no-checkpoint", action="store_true", help="Pure isolated DVC stage; operator records receipt separately"
    )
    args = parser.parse_args()
    output = args.output_dir or ROOT / "artifacts/evidence/knowledge_graph/relation_v3" / uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads((ROOT / "artifacts/benchmarks/fresh/biored/frozen-manifest.json").read_text())
    documents = {}
    for split, name in (("training", "relation-training.json"), ("development", "relation-development.json")):
        raw = (args.input_dir / name).read_bytes()
        if sha256(raw).hexdigest() != frozen["files"][name]:
            raise ValueError("Unapproved split or changed public annotations")
        documents[split] = json.loads(raw)
    assert not {d["document_id"] for d in documents["training"]} & {d["document_id"] for d in documents["development"]}
    legacy = {s: [r for d in docs for r in pair_observations(d)] for s, docs in documents.items()}
    typed = {s: [r for d in docs for r in contextual_pairs(d)] for s, docs in documents.items()}
    assert all(
        (a["document_id"], a["chemical"], a["disease"], a["target"])
        == (b["document_id"], b["chemical"], b["disease"], b["target"])
        for s in legacy
        for a, b in zip(legacy[s], typed[s], strict=True)
    )
    state = (
        json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
        if not args.no_checkpoint or not args.prior_encoder_dir
        else {}
    )
    prior = args.prior_encoder_dir or (ROOT / Path(state["knowledge_graph"]["relation_encoder_development"]).parent)
    old = json.loads((prior / "development-predictions.json").read_text())
    corrected, old_gate = exact_threshold(old, [r["probability"] for r in old])
    diagnostic = {
        "old_encoder_fixed_grid": json.loads((prior / "result.json").read_text())["selected"],
        "old_encoder_exact_pr_threshold": corrected,
        "old_encoder_precision_gate": old_gate,
        "splits": {
            s: {
                "pairs": len(legacy[s]),
                "association_positive": sum(r["target"] for r in legacy[s]),
                "legacy_positive_eligible": sum(r["target"] and r["eligible_span"] for r in legacy[s]),
                "typed_positive_eligible": sum(r["target"] and r["eligible_span"] for r in typed[s]),
                "unrepresentable_positive_training_rows": sum(r["target"] and not r["eligible_span"] for r in typed[s]),
                "native_types": dict(Counter(t for r in typed[s] for t in r["source_relation_types"])),
            }
            for s in legacy
        },
        "annotation_policy": "Published labels unchanged. Document-level positives lacking any eligible local span remain evaluation FN, excluded from span-feature training, never relabelled negative.",
        "causal_limits": "Threshold contribution isolated on same frozen predictions; representation/class imbalance effects require matched ablations, not asserted as sole causes.",
    }
    (output / "diagnosis.json").write_text(json.dumps(diagnostic, indent=2))
    methods = ["legacy_masked_tfidf", "typed_multiwindow_tfidf"] + (
        [] if args.lexical_only else ["typed_multiwindow_biomed_tfidf"]
    )
    contextual = None
    if not args.lexical_only:
        contextual = {s: contextual_vectors(v) for s, v in typed.items()}
    results = []
    for method in methods:
        rows = legacy if method.startswith("legacy") else typed
        train = rows["training"]
        dev = rows["development"]
        eligible = np.asarray([r["eligible_span"] for r in train])
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
        x_train = vectorizer.fit_transform(r["features_text"] for r in train)
        x_dev = vectorizer.transform(r["features_text"] for r in dev)
        if "biomed" in method:
            x_train = hstack([x_train, csr_matrix(contextual["training"])]).tocsr()
            x_dev = hstack([x_dev, csr_matrix(contextual["development"])]).tocsr()
        for c in (1.0, 10.0):
            model = LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=1000, random_state=42)
            model.fit(x_train[eligible], np.asarray([int(r["target"]) for r in train])[eligible])
            probabilities = model.predict_proba(x_dev)[:, 1].tolist()
            selected, gate = exact_threshold(dev, probabilities)
            name = method + "-C" + str(c)
            result = {
                "method": method,
                "C": c,
                "selected": selected,
                "precision_gate": gate,
                "train_pairs_used": int(eligible.sum()),
                "feature_count": x_train.shape[1],
                "promotion_allowed": False,
            }
            results.append(result)
            (output / (name + "-predictions.json")).write_text(
                json.dumps([{**r, "probability": p} for r, p in zip(dev, probabilities, strict=True)])
            )
            (output / (name + "-model.json")).write_text(
                json.dumps(
                    {
                        "coefficients": model.coef_[0].tolist(),
                        "intercept": float(model.intercept_[0]),
                        "vocabulary": {k: int(v) for k, v in vectorizer.vocabulary_.items()},
                        "idf": vectorizer.idf_.tolist(),
                        "contextual_backbone_revision": "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
                        if "biomed" in method
                        else None,
                    }
                )
            )
            print(json.dumps(result), flush=True)
    best = min(results, key=lambda r: (-r["selected"]["f1"], -r["selected"]["precision"], r["method"], r["C"]))
    report = {
        "diagnosis": diagnostic,
        "trials": results,
        "selected": best,
        "holdout_read": False,
        "clinical_approvals": 0,
        "canonical_graph_emission": False,
        "required_precision": 0.95,
        "minimum_precision_support": 20,
        "promotion_allowed": False,
        "reason": "New untouched independent evaluation and canonical five-predicate medical review still missing",
        "data_hashes": {n: frozen["files"][n] for n in ("relation-training.json", "relation-development.json")},
        "source_hashes": {
            str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), ROOT / "src/medical_ai/knowledge_graph/application/relation_development.py")
        },
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2))
    if not args.no_checkpoint:
        record_task(
            "kg_relation_context_development",
            "COMPLETED",
            acceptance=[
                "Matched train/dev ablations and exact PR operating points",
                "Published labels/spans retained; no holdout access",
                "No autonomous clinical graph assertion/promotion",
            ],
            evidence=[str(path.relative_to(ROOT)), str((output / "diagnosis.json").relative_to(ROOT))],
            details=report,
        )
        kg_task(
            "KG-006",
            "BLOCKED",
            evidence=[str(path.relative_to(ROOT)), *state["tasks"]["KG-006"]["evidence"]],
            details=report,
            blockers=[
                "Measured development changes are not independent holdout acceptance; native Association is not validated canonical five-predicate extraction."
            ],
        )
        update_graph_checkpoint(relation_context_development=str(path.relative_to(ROOT)))
    print(json.dumps({"result": str(path), "selected": best}), flush=True)


if __name__ == "__main__":
    main()
