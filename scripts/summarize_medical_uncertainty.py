"""Document-cluster bootstrap of frozen predictions; no model selection or new inference."""

import json
import random
from pathlib import Path

from scripts.knowledge_graph_status import update_graph_checkpoint
from scripts.project_status import record_task


def main():
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    root = Path(state["knowledge_graph"]["fresh_medical_holdout"]).parent
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in root.glob("*.json") if p.name != "result.json"]
    rows = [r for r in rows if "document_id" in r and "ner" in r]
    if len(rows) != 100:
        raise ValueError("Expected all 100 original holdout prediction documents")
    samples = {
        "baseline_ner_f1": [],
        "new_ner_f1": [],
        "baseline_link_accuracy": [],
        "new_link_accuracy": [],
        "native_association_precision": [],
        "native_association_f1": [],
    }
    rng = random.Random(42)
    for _ in range(2000):
        selected = rng.choices(rows, k=len(rows))
        for key, name in (("baseline_ner_f1", "gliner_disease_symptom_family"), ("new_ner_f1", "biomedical_family")):
            values = [r["ner"][name] for r in selected]
            samples[key].append(
                2 * sum(v["tp"] for v in values) / max(1, sum(v["predicted"] + v["gold"] for v in values))
            )
        links = [v for r in selected for v in r["links"] if v["gold"]]
        for key, name in (("baseline_link_accuracy", "baseline_code"), ("new_link_accuracy", "semantic_code")):
            samples[key].append(sum(v[name] in v["gold"] for v in links) / max(1, len(links)))
        relations = [v for r in selected for v in r["relations"]]
        tp = sum(v["prediction"] and v["target"] for v in relations)
        predicted = sum(v["prediction"] for v in relations)
        gold = sum(v["target"] for v in relations)
        samples["native_association_precision"].append(tp / max(1, predicted))
        samples["native_association_f1"].append(2 * tp / max(1, predicted + gold))
    intervals = {key: [sorted(values)[49], sorted(values)[1949]] for key, values in samples.items()}
    intervals["paired_ner_f1_delta"] = sorted(
        a - b for a, b in zip(samples["new_ner_f1"], samples["baseline_ner_f1"], strict=True)
    )
    intervals["paired_ner_f1_delta"] = [intervals["paired_ner_f1_delta"][49], intervals["paired_ner_f1_delta"][1949]]
    result = {
        "resampling_unit": "document",
        "draws": 2000,
        "seed": 42,
        "percentile_95_intervals": intervals,
        "scope": "Uncertainty conditional on this native English annotation cohort; pretraining overlap unknown, no Vietnamese/clinical generalization claim",
        "source_result": str(root / "result.json"),
        "model_selection_executed": False,
    }
    links = [v for r in rows for v in r["links"]]
    result["closed_world_unsupported_id_abstention"] = {}
    for name in ("baseline", "semantic"):
        tp = sum(not v["gold"] and v[name + "_code"] is None for v in links)
        predicted = sum(v[name + "_code"] is None for v in links)
        gold = sum(not v["gold"] for v in links)
        result["closed_world_unsupported_id_abstention"][name] = {
            "tp": tp,
            "predicted_nil": predicted,
            "unsupported_gold_ids": gold,
            "precision": tp / max(1, predicted),
            "recall": tp / max(1, gold),
            "warning": "Supported-registry identifier coverage only; not medical uncertainty or genuine clinical NIL labels",
        }
    path = root / "uncertainty.json"
    path.write_text(json.dumps(result, indent=2))
    record_task(
        "kg_medical_prediction_uncertainty",
        "COMPLETED",
        acceptance=["Document-cluster bootstrap uses only frozen predictions", "No threshold/model tuning"],
        evidence=[str(path)],
        details=result,
    )
    update_graph_checkpoint(fresh_medical_uncertainty=str(path))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
