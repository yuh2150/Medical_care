"""Fit candidate ranking on TRAIN, calibrate/select NIL policy on grouped DEVELOPMENT only."""

import json
import re
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from medical_ai.knowledge_graph.application.semantic_linking import SemanticContextualLinker, SemanticTermIndex
from medical_ai.knowledge_graph.domain.models import Mention
from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint


def observations(documents, linker, *, cap=None):
    rows = []
    for index, document in enumerate(documents):
        for annotation in document["mentions"]:
            if annotation["native_type"] != "DiseaseOrPhenotypicFeature":
                continue
            mention = Mention(
                surface=annotation["surface"],
                start=annotation["start"],
                end=annotation["end"],
                entity_type="Disease",
                confidence=1,
                extractor_revision="published-human-oracle-span",
            )
            gold = set(re.findall(r"\bD\d+\b", annotation["concepts"])) & linker.terminology.terms.keys()
            candidates = linker.rank(mention, context=document["text"])
            rows.append(
                {
                    "document_id": document["document_id"],
                    "surface": mention.surface,
                    "gold": sorted(gold),
                    "candidates": candidates,
                }
            )
            if cap and len(rows) >= cap:
                return rows
        if (index + 1) % 20 == 0:
            print(f"Linking development documents {index + 1}/{len(documents)}", flush=True)
    return rows


def main():
    import torch
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    torch.set_num_threads(4)
    payload = json.loads(Path("artifacts/ontology/mesh2026/draft-registry.json").read_text(encoding="utf-8"))
    embeddings = BgeM3Embedding(model_name="artifacts/models/bge-m3")
    embeddings._load_model().max_seq_length = 256
    semantic = SemanticTermIndex("artifacts/ontology/mesh2026/semantic-bge-m3-v2", payload, embeddings)
    linker = SemanticContextualLinker(payload, semantic)
    root = Path("artifacts/benchmarks/fresh/biored")
    output = Path("artifacts/evidence/knowledge_graph/linking_development") / uuid4().hex
    output.mkdir(parents=True)
    training = json.loads((root / "training.json").read_text(encoding="utf-8"))
    training.sort(key=lambda d: sha256(d["document_id"].encode()).hexdigest())
    train_rows = observations(training, linker, cap=500)
    x, y = [], []
    for row in train_rows:
        for candidate in row["candidates"]:
            x.append(linker.features(candidate))
            y.append(candidate["code"] in row["gold"])
    if len(set(y)) < 2:
        raise ValueError("Reranking labels must contain positive and negative candidates")
    linker.reranker = LogisticRegression(C=1, class_weight="balanced", max_iter=500, random_state=42).fit(x, y)
    development = json.loads((root / "development.json").read_text(encoding="utf-8"))
    rows = observations(development, linker)
    calibration = [
        row for row in rows if int(sha256(row["document_id"].encode()).hexdigest(), 16) % 2 == 0 and row["candidates"]
    ]
    selection = [row for row in rows if int(sha256(row["document_id"].encode()).hexdigest(), 16) % 2 == 1]
    linker.calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        [r["candidates"][0]["score"] for r in calibration],
        [r["candidates"][0]["code"] in r["gold"] for r in calibration],
    )
    trials = []
    for threshold in (0.8, 0.85, 0.9, 0.95, 0.98, 1.0):
        for margin in (0.0, 0.01, 0.05, 0.1):
            linker.policy = {"minimum_score": threshold, "minimum_margin": margin}
            selected = [(row, linker.decide(row["candidates"])) for row in selection]
            accepted = [(row, best) for row, best in selected if best]
            correct = sum(best["code"] in row["gold"] for row, best in accepted)
            precision = correct / len(accepted) if accepted else None
            trials.append(
                {
                    **linker.policy,
                    "accepted": len(accepted),
                    "correct": correct,
                    "precision": precision,
                    "eligible": len(accepted) >= 20 and precision >= 0.95,
                }
            )
    eligible = [row for row in trials if row["eligible"]]
    selected = (
        min(
            eligible,
            key=lambda row: (-row["correct"], -row["precision"], -row["minimum_score"], -row["minimum_margin"]),
        )
        if eligible
        else {
            "minimum_score": 1.1,
            "minimum_margin": 1.0,
            "accepted": 0,
            "correct": 0,
            "precision": None,
            "eligible": False,
        }
    )
    policy = {key: selected[key] for key in ("minimum_score", "minimum_margin")}
    (output / "candidate-reranker.json").write_text(
        json.dumps(
            {"coefficients": linker.reranker.coef_[0].tolist(), "intercept": float(linker.reranker.intercept_[0])}
        )
    )
    (output / "nil-calibrator.json").write_text(
        json.dumps({"x": linker.calibrator.X_thresholds_.tolist(), "y": linker.calibrator.y_thresholds_.tolist()})
    )
    (output / "policy.json").write_text(json.dumps(policy, indent=2))
    (output / "development-observations.json").write_text(json.dumps(rows))
    result = {
        "policy": policy,
        "selection": selected,
        "trials": trials,
        "training_oracle_mentions": len(train_rows),
        "development_oracle_mentions": len(rows),
        "calibration_split": "PMID SHA parity, distinct from selection",
        "calibration_rows": len(calibration),
        "selection_rows": len(selection),
        "development_candidate_recall_at_64": sum(
            bool(set(row["gold"]) & {c["code"] for c in row["candidates"]}) for row in rows
        )
        / max(1, sum(bool(row["gold"]) for row in rows)),
        "holdout_used": False,
        "clinical_approvals": 0,
        "terms_sha256": payload["sha256"],
        "policy_precision_requirement": 0.95,
        "files": {p.name: sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()},
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2))
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    kg_task(
        "KG-005",
        "BLOCKED",
        evidence=[str(path), str(output / "development-observations.json"), *state["tasks"]["KG-005"]["evidence"]],
        details=result,
        blockers=[
            "Candidate reranking and NIL calibrated on development only; new holdout and clinical EN/VI accuracy/approval gates are not yet satisfied."
        ],
    )
    update_graph_checkpoint(semantic_linker_policy=str(path))
    print(json.dumps({k: v for k, v in result.items() if k not in {"trials", "files"}}), flush=True)


if __name__ == "__main__":
    main()
