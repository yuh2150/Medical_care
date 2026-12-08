"""Train/select native Association classification from independent human annotations, not co-occurrence labels."""

import json
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from medical_ai.knowledge_graph.application.association_model import binary_metrics, pair_observations
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint


def main():
    root = Path("artifacts/benchmarks/fresh/biored")
    training = json.loads((root / "relation-training.json").read_text(encoding="utf-8"))
    development = json.loads((root / "relation-development.json").read_text(encoding="utf-8"))
    assert not {d["document_id"] for d in training} & {d["document_id"] for d in development}
    train_rows = [row for document in training for row in pair_observations(document)]
    dev_rows = [row for document in development for row in pair_observations(document)]
    vectorizer = HashingVectorizer(n_features=65536, alternate_sign=False, ngram_range=(1, 2), norm="l2")
    features = vectorizer.transform(row["features_text"] for row in train_rows)
    model = LogisticRegression(C=1, class_weight="balanced", max_iter=500, random_state=42).fit(
        features, [row["target"] for row in train_rows]
    )
    probabilities = model.predict_proba(vectorizer.transform(row["features_text"] for row in dev_rows))[:, 1]
    expected = [row["target"] for row in dev_rows]
    trials = []
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        predicted = [row["eligible_span"] and p >= threshold for row, p in zip(dev_rows, probabilities, strict=True)]
        trials.append({"threshold": threshold, **binary_metrics(expected, predicted)})
    selected = min(trials, key=lambda row: (-row["f1"], -row["precision"], -row["threshold"]))
    output = Path("artifacts/evidence/knowledge_graph/association_development") / uuid4().hex
    output.mkdir(parents=True)
    model_path = output / "model.json"
    model_path.write_text(
        json.dumps(
            {
                "coefficients": model.coef_[0].tolist(),
                "intercept": float(model.intercept_[0]),
                "threshold": selected["threshold"],
            }
        )
    )
    report = {
        "scope": "Native BioRED Association one-v-rest on oracle Chemical/Disease entities; other relation labels retained, not reinterpreted as clinical contraindications or treatments",
        "train_pairs": len(train_rows),
        "development_pairs": len(dev_rows),
        "trials": trials,
        "selected": selected,
        "literal_baseline": binary_metrics(expected, [row["literal_baseline"] for row in dev_rows]),
        "holdout_used": False,
        "cooccurrence_only_emission_allowed": False,
        "clinical_approvals": 0,
        "model_path": str(model_path),
        "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "data_manifest_sha256": sha256((root / "frozen-manifest.json").read_bytes()).hexdigest(),
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2))
    (output / "development-observations.json").write_text(json.dumps(dev_rows))
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    kg_task(
        "KG-006",
        "BLOCKED",
        evidence=[str(path), str(output / "development-observations.json"), *state["tasks"]["KG-006"]["evidence"]],
        details=report,
        blockers=[
            "Native independent annotation precision/recall/F1 measured on development; fresh holdout and five-predicate clinical acceptance remain required."
        ],
    )
    update_graph_checkpoint(association_model_development=str(path))
    print(
        json.dumps({"selected": selected, "baseline": report["literal_baseline"], "pairs": len(dev_rows)}), flush=True
    )


if __name__ == "__main__":
    main()
