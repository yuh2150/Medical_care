"""Freeze public human-annotated BioRED holdout before model selection; never imports serving data."""

import json
import re
import zipfile
from hashlib import sha256
from pathlib import Path

import requests

from scripts.evaluate_disease_linking import parse_pubtator
from scripts.project_status import record_task

ROOT = Path("artifacts/benchmarks/fresh/biored")


def bioc_documents(payload):
    documents = []
    for source in payload["documents"]:
        size = max(p["offset"] + len(p["text"]) for p in source["passages"])
        chars = [" "] * size
        annotations = []
        for passage in source["passages"]:
            chars[passage["offset"] : passage["offset"] + len(passage["text"])] = passage["text"]
            for annotation in passage.get("annotations", []):
                for location in annotation["locations"]:
                    annotations.append(
                        {
                            "start": location["offset"],
                            "end": location["offset"] + location["length"],
                            "surface": annotation["text"],
                            "native_type": annotation["infons"]["type"],
                            "concepts": annotation["infons"].get("identifier", ""),
                            "annotation_id": annotation["id"],
                        }
                    )
        text = "".join(chars)
        for annotation in annotations:
            if text[annotation["start"] : annotation["end"]] != annotation["surface"]:
                raise ValueError("Published BioC offsets do not match original text")
        documents.append(
            {
                "document_id": str(source["id"]),
                "text": text,
                "mentions": annotations,
                "relations": source.get("relations", []),
            }
        )
    return documents


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("README.txt", "BIORED.zip"):
        path = ROOT / name
        if not path.exists():
            response = requests.get("https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/" + name, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
    if "PUBLIC DOMAIN NOTICE" not in (ROOT / "README.txt").read_text():
        raise PermissionError("Dataset reuse notice is not verified")
    ncbi_root = Path("artifacts/evidence/knowledge_graph/ncbi_disease")
    ncbi_train = ROOT / "NCBItrainset_corpus.txt"
    if not ncbi_train.exists():
        response = requests.get(
            "https://raw.githubusercontent.com/spyysalo/ncbi-disease/5a266c6fc76fb2b5184cfa397ff0a5ecdb133aec/original-data/train/NCBItrainset_corpus.txt",
            timeout=30,
        )
        response.raise_for_status()
        ncbi_train.write_bytes(response.content)
    # Only identifiers from the old test are consulted, never its labels or outcomes.
    old_test_ids = set(re.findall(r"^(\d+)\|t\|", (ncbi_root / "NCBItestset_corpus.txt").read_text(), re.MULTILINE))
    ncbi_dev = parse_pubtator((ncbi_root / "NCBIdevelopset_corpus.txt").read_text(encoding="utf-8"))
    old_seen = old_test_ids | {d["document_id"] for d in ncbi_dev}
    with zipfile.ZipFile(ROOT / "BIORED.zip") as archive:
        train = bioc_documents(json.loads(archive.read("BioRED/Train.BioC.JSON")))
        development = bioc_documents(json.loads(archive.read("BioRED/Dev.BioC.JSON")))
        # Seal archive member and identifiers; no holdout labels enter development files.
        holdout_payload = json.loads(archive.read("BioRED/Test.BioC.JSON"))
        holdout_ids = [
            str(document["id"]) for document in holdout_payload["documents"] if str(document["id"]) not in old_seen
        ]
        holdout_member_sha = sha256(archive.read("BioRED/Test.BioC.JSON")).hexdigest()
    dev_ids = {d["document_id"] for d in development} | {d["document_id"] for d in ncbi_dev}
    holdout_ids = sorted(set(holdout_ids) - dev_ids)
    training = {}
    invalid_training_documents = []
    ncbi_training_documents = []
    for block in re.split(r"\n\s*\n", ncbi_train.read_text(encoding="utf-8").strip()):
        try:
            ncbi_training_documents.extend(parse_pubtator(block))
        except ValueError as exc:
            invalid_training_documents.append({"document_id": block.split("|", 1)[0], "reason": str(exc)})
    for document in ncbi_training_documents:
        document["mentions"] = [
            {**mention, "native_type": "DiseaseOrPhenotypicFeature"} for mention in document["mentions"]
        ]
        training[document["document_id"]] = document
    training.update({document["document_id"]: document for document in train})
    training = [document for key, document in training.items() if key not in dev_ids | set(holdout_ids) | old_test_ids]
    for document in ncbi_dev:
        document["mentions"] = [
            {**mention, "native_type": "DiseaseOrPhenotypicFeature"} for mention in document["mentions"]
        ]
    development_ids = {d["document_id"] for d in development}
    dev_ner = [*development, *[d for d in ncbi_dev if d["document_id"] not in development_ids]]
    assert not {d["document_id"] for d in training} & {d["document_id"] for d in dev_ner}
    assert not {d["document_id"] for d in training + dev_ner} & set(holdout_ids)
    for name, data in (
        ("training.json", training),
        ("development.json", dev_ner),
        ("relation-development.json", development),
        ("relation-training.json", train),
    ):
        path = ROOT / name
        serialized = json.dumps(data, ensure_ascii=False, sort_keys=True)
        if path.exists() and path.read_text(encoding="utf-8") != serialized:
            raise ValueError("A frozen development corpus changed")
        path.write_text(serialized, encoding="utf-8")
    manifest = {
        "source": "https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/",
        "archive_sha256": sha256((ROOT / "BIORED.zip").read_bytes()).hexdigest(),
        "rights_sha256": sha256((ROOT / "README.txt").read_bytes()).hexdigest(),
        "holdout_member_sha256": holdout_member_sha,
        "training_documents": len(training),
        "development_documents": len(dev_ner),
        "holdout_ids": holdout_ids,
        "old_test_ids_excluded": sorted(old_test_ids),
        "holdout_not_used_for_selection": True,
        "native_ner_label": "DiseaseOrPhenotypicFeature",
        "project_mapping": "Disease/Symptom family; not seven-type clinical validation",
        "pretraining_overlap_unknown": True,
        "clinical_approvals": 0,
        "invalid_training_documents_excluded": invalid_training_documents,
        "ncbi_training_raw_sha256": sha256(ncbi_train.read_bytes()).hexdigest(),
        "ncbi_training_rights_sha256": sha256((ncbi_root / "mirror-licence.txt").read_bytes()).hexdigest(),
        "files": {
            name: sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("training.json", "development.json", "relation-development.json", "relation-training.json")
        },
    }
    path = ROOT / "frozen-manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("The sealed holdout manifest cannot be changed")
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    record_task(
        "kg_fresh_benchmark_preparation",
        "COMPLETED",
        acceptance=[
            "Human annotation rights retained",
            "Document-disjoint training/development/new holdout sealed before selection",
            "Old test labels are not development data",
        ],
        evidence=[str(path), str(ROOT / "README.txt")],
        details={k: v for k, v in manifest.items() if k not in {"holdout_ids", "old_test_ids_excluded", "files"}},
    )
    print(
        json.dumps({"training": len(training), "development": len(dev_ner), "new_holdout": len(holdout_ids)}),
        flush=True,
    )


if __name__ == "__main__":
    main()
