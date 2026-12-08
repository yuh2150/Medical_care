"""Real published NCBI Disease development/test evaluation, isolated from serving and training."""

import argparse
import json
import random
import re
import time
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import requests

from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint
from scripts.project_status import record_task


def parse_pubtator(content):
    documents = []
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = block.splitlines()
        title = next((line.split("|t|", 1)[1] for line in lines if "|t|" in line), None)
        abstract = next((line.split("|a|", 1)[1] for line in lines if "|a|" in line), None)
        if title is None or abstract is None:
            continue
        text = title + " " + abstract
        mentions = []
        for line in lines:
            parts = line.split("\t")
            if len(parts) >= 6:
                start, end = int(parts[1]), int(parts[2])
                if text[start:end] != parts[3]:
                    raise ValueError("Published annotation offsets do not match original text")
                mentions.append({"start": start, "end": end, "surface": parts[3], "concepts": parts[5]})
        documents.append({"document_id": lines[0].split("|", 1)[0], "text": text, "mentions": mentions})
    return documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    root = Path("artifacts/evidence/knowledge_graph/ncbi_disease")
    root.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    receipt = []
    revision = "5a266c6fc76fb2b5184cfa397ff0a5ecdb133aec"
    base = f"https://raw.githubusercontent.com/spyysalo/ncbi-disease/{revision}/original-data/"
    policy_url = base + "LICENSE"
    policy = root / "mirror-licence.txt"
    if not policy.exists():
        response = session.get(policy_url, timeout=30)
        response.raise_for_status()
        policy.write_bytes(response.content)
    if "PUBLIC DOMAIN NOTICE" not in policy.read_text(encoding="utf-8"):
        raise RuntimeError("Primary corpus reuse notice unavailable")
    splits = {}
    for split, (folder, filename) in {
        "development": ("devel", "NCBIdevelopset_corpus.txt"),
        "holdout": ("test", "NCBItestset_corpus.txt"),
    }.items():
        path = root / filename
        url = base + folder + "/" + filename
        if not path.exists():
            response = session.get(url, timeout=30)
            response.raise_for_status()
            path.write_bytes(response.content)
        splits[split] = parse_pubtator(path.read_text(encoding="utf-8-sig"))
        receipt.append(
            {
                "split": split,
                "source": url,
                "path": str(path),
                "sha256": sha256(path.read_bytes()).hexdigest(),
                "documents": len(splits[split]),
                "gold_mentions": sum(len(d["mentions"]) for d in splits[split]),
            }
        )
    if {d["document_id"] for d in splits["development"]} & {d["document_id"] for d in splits["holdout"]}:
        raise ValueError("Published document splits overlap")
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "license_notice": policy_url,
                "license_sha256": sha256(policy.read_bytes()).hexdigest(),
                "attribution": "Dogan, Leaman and Lu: NCBI Disease Corpus, 2014",
                "source_receipts": receipt,
                "annotation_origin": "Published independently annotated NCBI Disease corpus; no local medical approval or generated gold labels",
                "serving_imported": False,
                "pretraining_overlap_unknown": True,
                "mirror_revision": revision,
                "mirror_reference": "https://huggingface.co/datasets/ncbi/ncbi_disease/blob/main/ncbi_disease.py",
                "primary_http_error_retained": str(root / "rights.html"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    record_task(
        "kg_public_annotation_import",
        "COMPLETED",
        acceptance=[
            "Real published independently annotated corpus, rights, pinned mirror revision and disjoint document spans retained"
        ],
        evidence=[str(root / "manifest.json"), str(policy), *[row["path"] for row in receipt]],
        details={
            "mirror_referenced_by_official_ncbi_loader": True,
            "documents": {split: len(documents) for split, documents in splits.items()},
            "clinical_approvals": 0,
        },
    )
    if args.download_only:
        print(json.dumps(receipt), flush=True)
        return
    import torch

    from medical_ai.knowledge_graph.application.extraction import GlinerMedicalNer
    from medical_ai.knowledge_graph.application.terminology import ContextualEntityLinker, DraftTerminologyIndex
    from medical_ai.knowledge_graph.domain.models import Mention
    from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding

    torch.set_num_threads(4)
    models = json.loads(Path("artifacts/evidence/knowledge_graph/model_assets.json").read_text())
    ner = GlinerMedicalNer(
        "artifacts/models/gliner-multi-v2.1",
        revision=models["revision"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    embeddings = BgeM3Embedding(model_name="artifacts/models/bge-m3")
    linker = ContextualEntityLinker(
        DraftTerminologyIndex(
            json.loads(Path("artifacts/ontology/mesh2026/draft-registry.json").read_text(encoding="utf-8")),
            embeddings=embeddings,
        )
    )
    report = {
        "scope": "Published English disease NER and oracle-span linking; not seven-type EN/VI or clinical serving acceptance",
        "thresholds_frozen_before_holdout": True,
        "training_executed": False,
        "clinical_approvals": 0,
        "splits": {},
    }
    for split, documents in splits.items():
        true_positive = predicted = gold_count = correct = linked = linkable = 0
        nil_tp = nil_predicted = nil_gold = 0
        started = time.perf_counter()
        rows = []
        ner_outputs = []
        document_counts = []
        for index, document in enumerate(documents, 1):
            found = [m for m in ner.extract(document["text"]) if m.entity_type == "Disease"]
            gold = {(m["start"], m["end"]) for m in document["mentions"]}
            doc_tp = len(gold & {(m.start, m.end) for m in found})
            true_positive += doc_tp
            predicted += len(found)
            gold_count += len(gold)
            before_correct, before_linkable = correct, linkable
            ner_outputs.append(
                {
                    "document_id": document["document_id"],
                    "source_text_sha256": sha256(document["text"].encode()).hexdigest(),
                    "predictions": [m.model_dump(mode="json") for m in found],
                    "gold_spans": sorted(gold),
                }
            )
            for mention in document["mentions"]:
                annotated = Mention(
                    surface=mention["surface"],
                    start=mention["start"],
                    end=mention["end"],
                    entity_type="Disease",
                    confidence=1,
                    extractor_revision="NCBI-published-human-gold",
                )
                concept = linker.link(annotated, tenant_id="ncbi-evaluation-only", context=document["text"])
                accepted_codes = set(re.findall(r"\bD\d+\b", mention["concepts"])) & linker.terminology.terms.keys()
                is_nil = concept.linking_status == "NIL"
                supported = bool(accepted_codes)
                linkable += supported
                linked += not is_nil
                hit = concept.concept_id.removeprefix("MESH:") in accepted_codes
                correct += hit
                nil_tp += is_nil and not supported
                nil_predicted += is_nil
                nil_gold += not supported
                rows.append(
                    {
                        "document_id": document["document_id"],
                        "span": [mention["start"], mention["end"]],
                        "gold_concepts": mention["concepts"],
                        "prediction": concept.model_dump(mode="json"),
                        "single_namespace_supported": supported,
                        "correct_mesh_link": hit,
                    }
                )
            document_counts.append(
                {
                    "tp": doc_tp,
                    "predicted": len(found),
                    "gold": len(gold),
                    "correct_links": correct - before_correct,
                    "supported_links": linkable - before_linkable,
                }
            )
            if index % 20 == 0:
                print(f"NCBI {split}: {index}/{len(documents)}", flush=True)
        precision, recall = true_positive / max(1, predicted), true_positive / max(1, gold_count)
        rng = random.Random(0)
        f1_samples, link_samples = [], []
        for _ in range(2000):
            sample = rng.choices(document_counts, k=len(document_counts))
            f1_samples.append(
                2 * sum(row["tp"] for row in sample) / max(1, sum(row["predicted"] + row["gold"] for row in sample))
            )
            link_samples.append(
                sum(row["correct_links"] for row in sample) / max(1, sum(row["supported_links"] for row in sample))
            )
        f1_samples.sort()
        link_samples.sort()
        report["splits"][split] = {
            "documents": len(documents),
            "gold_mentions": gold_count,
            "predicted_disease_mentions": predicted,
            "strict_entity_precision": precision,
            "strict_entity_recall": recall,
            "strict_entity_f1": 2 * true_positive / max(1, predicted + gold_count),
            "oracle_span_mesh_link_accuracy": correct / max(1, linkable),
            "supported_mesh_mentions": linkable,
            "predicted_links": linked,
            "nil_precision": nil_tp / max(1, nil_predicted),
            "nil_recall": nil_tp / max(1, nil_gold),
            "nil_definition": "Gold has no supported MeSH 2026 ID (includes OMIM/obsolete IDs); not clinical uncertainty",
            "elapsed_seconds": time.perf_counter() - started,
            "document_bootstrap_95_ci": {
                "entity_f1": [f1_samples[49], f1_samples[1949]],
                "link_accuracy": [link_samples[49], link_samples[1949]],
                "draws": 2000,
                "seed": 0,
            },
            "ner_predictions": ner_outputs,
            "rows": rows,
        }
    output = root / "evaluations" / uuid4().hex
    output.mkdir(parents=True)
    report["model_revision"] = models["revision"]
    report["source_fingerprints"] = {
        str(p): sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), Path("src/medical_ai/knowledge_graph/application/terminology.py"))
    }
    path = output / "result.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for task in ("KG-003", "KG-004", "KG-005"):
        kg_task(
            task,
            "BLOCKED",
            evidence=[str(path), str(root / "manifest.json"), str(policy)],
            details={
                "benchmark": {
                    k: {a: b for a, b in v.items() if a not in {"rows", "ner_predictions"}}
                    for k, v in report["splits"].items()
                },
                "blocker_type": "EXPERT_REVIEW_AND_QUALITY",
            },
            blockers=[
                "Actual independent English disease annotations evaluated. Seven-type Vietnamese/clinical context labels and acceptance thresholds remain unmet/unvalidated; no clinical approval inferred."
            ],
        )
    update_graph_checkpoint(latest_ncbi_evaluation=str(path))
    print(
        json.dumps(
            {
                split: {k: v for k, v in row.items() if k not in {"rows", "ner_predictions"}}
                for split, row in report["splits"].items()
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
