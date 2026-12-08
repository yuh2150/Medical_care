"""Consume the sealed BioRED holdout once, after freezing all development-selected artifacts."""

import json
import re
import time
import zipfile
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.prepare_medical_benchmarks_v2 import bioc_documents


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def span_metrics(tp, predicted, gold):
    return {
        "tp": tp,
        "predicted": predicted,
        "gold": gold,
        "precision": tp / max(1, predicted),
        "recall": tp / max(1, gold),
        "f1": 2 * tp / max(1, predicted + gold),
    }


def main():
    import torch

    from medical_ai.knowledge_graph.application.association_model import (
        NativeAssociationModel,
        binary_metrics,
        pair_observations,
    )
    from medical_ai.knowledge_graph.application.extraction import GlinerMedicalNer
    from medical_ai.knowledge_graph.application.semantic_linking import load_semantic_linker
    from medical_ai.knowledge_graph.application.terminology import ContextualEntityLinker, DraftTerminologyIndex
    from medical_ai.knowledge_graph.domain.models import Mention
    from medical_ai.knowledge_graph.infrastructure.biomedical_ner import BiomedicalTokenNer
    from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding

    torch.set_num_threads(4)
    root = Path("artifacts/benchmarks/fresh/biored")
    manifest = json.loads((root / "frozen-manifest.json").read_text())
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    ner_report_path = Path(state["tasks"]["kg_ner_domain_training"]["evidence"][0])
    ner_report = json.loads(ner_report_path.read_text())
    for name, expected in ner_report["checkpoint_files"].items():
        if digest(Path(ner_report["checkpoint"]) / name) != expected:
            raise ValueError("Development-selected NER checkpoint changed")
    linking_report_path = Path(state["knowledge_graph"]["semantic_linker_policy"])
    association_report_path = Path(state["knowledge_graph"]["association_model_development"])
    association_report = json.loads(association_report_path.read_text())
    if digest(association_report["model_path"]) != association_report["model_sha256"]:
        raise ValueError("Association checkpoint changed")
    if digest(root / "BIORED.zip") != manifest["archive_sha256"]:
        raise ValueError("Benchmark archive changed")
    for name, expected in manifest["files"].items():
        if digest(root / name) != expected:
            raise ValueError("Frozen training/development corpus changed")
    pinned = {
        str(p): digest(p)
        for p in [
            ner_report_path,
            linking_report_path,
            association_report_path,
            root / "frozen-manifest.json",
            Path(__file__),
            Path("src/medical_ai/knowledge_graph/infrastructure/biomedical_ner.py"),
            Path("src/medical_ai/knowledge_graph/application/semantic_linking.py"),
            Path("src/medical_ai/knowledge_graph/application/association_model.py"),
            Path("src/medical_ai/knowledge_graph/application/extraction.py"),
            Path("src/medical_ai/knowledge_graph/application/terminology.py"),
            Path("artifacts/evidence/knowledge_graph/model_assets.json"),
            Path("artifacts/ontology/mesh2026/semantic-bge-m3-v2/manifest.json"),
            *Path(ner_report["checkpoint"]).glob("*"),
        ]
        if Path(p).is_file()
    }
    seal = root / "holdout-consumption.json"
    if seal.exists():
        receipt = json.loads(seal.read_text())
        if receipt["frozen_artifacts"] != pinned:
            raise ValueError("Holdout already consumed with another configuration; use a new independent benchmark")
        output = Path(receipt["output"])
        if (output / "result.json").exists():
            print((output / "result.json").read_text(), flush=True)
            return
    else:
        output = Path("artifacts/evidence/knowledge_graph/fresh_holdout") / uuid4().hex
        output.mkdir(parents=True)
        seal.write_text(
            json.dumps(
                {"frozen_artifacts": pinned, "output": str(output), "selection_finished_before_label_access": True},
                indent=2,
            )
        )
    with zipfile.ZipFile(root / "BIORED.zip") as archive:
        member = archive.read("BioRED/Test.BioC.JSON")
    if sha256(member).hexdigest() != manifest["holdout_member_sha256"]:
        raise ValueError("Sealed holdout member changed")
    documents = [d for d in bioc_documents(json.loads(member)) if d["document_id"] in manifest["holdout_ids"]]
    development = json.loads((root / "development.json").read_text(encoding="utf-8"))
    training = json.loads((root / "training.json").read_text(encoding="utf-8"))
    previous = training + development
    if {d["document_id"] for d in documents} & {d["document_id"] for d in previous} or {
        digest_text(d["text"]) for d in documents
    } & {digest_text(d["text"]) for d in previous}:
        raise ValueError("Holdout document/text overlap")
    assets = json.loads(Path("artifacts/evidence/knowledge_graph/model_assets.json").read_text())
    for asset in assets["files"]:
        if digest(asset["path"]) != asset["sha256"]:
            raise ValueError("Baseline NER assets changed")
    generic = GlinerMedicalNer("artifacts/models/gliner-multi-v2.1", revision=assets["revision"], device="cuda")
    specialist = BiomedicalTokenNer(ner_report["checkpoint"], revision=digest(ner_report_path), device="cuda")
    embeddings = BgeM3Embedding(model_name="artifacts/models/bge-m3")
    embeddings._load_model().max_seq_length = 256
    semantic = load_semantic_linker(linking_report_path, embeddings)
    baseline = ContextualEntityLinker(DraftTerminologyIndex(semantic.terminology.payload, embeddings=embeddings))
    association = NativeAssociationModel(json.loads(Path(association_report["model_path"]).read_text()))
    rows = []
    for i, document in enumerate(documents):
        cache = output / (document["document_id"] + ".json")
        if cache.exists():
            rows.append(json.loads(cache.read_text(encoding="utf-8")))
            continue
        text = document["text"]
        expected = {
            (m["start"], m["end"]) for m in document["mentions"] if m["native_type"] == "DiseaseOrPhenotypicFeature"
        }
        ner = {}
        for name, model in (("gliner_disease_symptom_family", generic), ("biomedical_family", specialist)):
            started = time.perf_counter()
            predictions = [m for m in model.extract(text) if m.entity_type in {"Disease", "Symptom"}]
            spans = {(m.start, m.end) for m in predictions}
            ner[name] = {
                **span_metrics(len(spans & expected), len(spans), len(expected)),
                "seconds": time.perf_counter() - started,
                "predictions": [m.model_dump(mode="json") for m in predictions],
            }
        links = []
        for annotation in document["mentions"]:
            if annotation["native_type"] != "DiseaseOrPhenotypicFeature":
                continue
            mention = Mention(
                surface=annotation["surface"],
                start=annotation["start"],
                end=annotation["end"],
                entity_type="Disease",
                confidence=1,
                extractor_revision="published-oracle",
            )
            gold = set(re.findall(r"\bD\d+\b", annotation["concepts"])) & semantic.terminology.terms.keys()
            started = time.perf_counter()
            candidates = semantic.rank(mention, context=text)
            selected = semantic.decide(candidates)
            semantic_seconds = time.perf_counter() - started
            started = time.perf_counter()
            old = baseline.link(mention, tenant_id="isolated-biored-evaluation", context=text)
            old_code = old.concept_id.rsplit(":", 1)[-1] if old.linking_status == "CANDIDATE" else None
            links.append(
                {
                    "surface": mention.surface,
                    "gold": sorted(gold),
                    "native_gold": annotation["concepts"],
                    "candidate_codes": [c["code"] for c in candidates],
                    "semantic_code": selected["code"] if selected else None,
                    "baseline_code": old_code,
                    "semantic_seconds": semantic_seconds,
                    "baseline_seconds": time.perf_counter() - started,
                }
            )
        pairs = list(pair_observations(document))
        probabilities = association.probabilities(pairs)
        relation_rows = [
            {**r, "probability": p, "prediction": bool(r["eligible_span"] and p >= association.threshold)}
            for r, p in zip(pairs, probabilities, strict=True)
        ]
        row = {"document_id": document["document_id"], "ner": ner, "links": links, "relations": relation_rows}
        cache.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
        rows.append(row)
        print(f"Fresh holdout {i + 1}/{len(documents)}", flush=True)
    ner = {}
    for name in rows[0]["ner"]:
        values = [r["ner"][name] for r in rows]
        ner[name] = {
            **span_metrics(*(sum(v[k] for v in values) for k in ("tp", "predicted", "gold"))),
            "seconds": sum(v["seconds"] for v in values),
        }
    links = [v for row in rows for v in row["links"]]
    supported = [v for v in links if v["gold"]]
    linking = {
        "oracle_mentions": len(links),
        "supported_mesh_mentions": len(supported),
        "unsupported_is_not_proven_clinical_nil": True,
        "candidate_recall_at_64": sum(bool(set(v["gold"]) & set(v["candidate_codes"])) for v in supported)
        / max(1, len(supported)),
    }
    for name in ("semantic", "baseline"):
        accepted = [v for v in links if v[name + "_code"]]
        correct = sum(v[name + "_code"] in v["gold"] for v in accepted)
        linking[name] = {
            "supported_accuracy": sum(v[name + "_code"] in v["gold"] for v in supported) / max(1, len(supported)),
            "accepted": len(accepted),
            "accepted_precision": correct / max(1, len(accepted)),
            "coverage": len(accepted) / max(1, len(links)),
            "seconds": sum(v[name + "_seconds"] for v in links),
        }
    pairs = [r for row in rows for r in row["relations"]]
    relation = {
        "native_association": binary_metrics([r["target"] for r in pairs], [r["prediction"] for r in pairs]),
        "literal_baseline": binary_metrics([r["target"] for r in pairs], [r["literal_baseline"] for r in pairs]),
        "pairs": len(pairs),
        "oracle_entities": True,
        "canonical_five_predicates_validated": False,
    }
    report = {
        "documents": len(documents),
        "ner": ner,
        "linking": linking,
        "relation": relation,
        "frozen_artifacts": pinned,
        "clinical_approvals": 0,
        "generation_calls": 0,
        "scope": "Published English Disease/Phenotype family and native Association; not seven-type EN/VI clinical acceptance",
        "pretraining_overlap_unknown": True,
        "graph_rag_default_enabled": False,
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for task in ("KG-004", "KG-005", "KG-006", "KG-015"):
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(path), str(seal), *state["tasks"][task]["evidence"]],
            details=report,
            blockers=[
                "New independent English holdout evaluated; seven-type EN/VI and five-predicate clinical quality/approval gates remain unmet."
            ],
        )
    update_graph_checkpoint(fresh_medical_holdout=str(path))
    print(json.dumps(report), flush=True)


def digest_text(text):
    return sha256(" ".join(text.lower().split()).encode()).hexdigest()


if __name__ == "__main__":
    main()
