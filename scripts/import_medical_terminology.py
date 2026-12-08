"""Import source-authored MeSH 2026 terminology and CC0 Vietnamese Wikidata labels into draft storage."""

import gzip
import json
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import requests

from scripts.knowledge_graph_status import kg_task, update_graph_checkpoint


def main():
    root = Path("artifacts/ontology/mesh2026")
    root.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "MedicalCare-Research/1.0 (draft terminology ingestion; no clinical release)"
    receipts = []

    def fetch(url, filename):
        path = root / filename
        if not path.exists():
            response = session.get(url, timeout=60)
            response.raise_for_status()
            path.write_bytes(response.content)
        receipts.append({"url": url, "path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()})
        return path

    policy = fetch("https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html", "mesh-terms.html")
    text = policy.read_text(encoding="utf-8")
    if "NLM freely provides MeSH data" not in text or "acknowledge NLM" not in text:
        raise RuntimeError("MeSH reuse terms changed; rights must be re-evaluated")
    archive = fetch("https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh/desc2026.gz", "desc2026.gz")
    terms = {}
    with archive.open("rb") as probe:
        compressed = probe.read(2) == b"\x1f\x8b"
    # requests transparently decodes Content-Encoding:gzip on some NLM responses.
    with (gzip.open(archive, "rb") if compressed else archive.open("rb")) as stream:
        for _, record in ET.iterparse(stream, events=("end",)):
            if record.tag != "DescriptorRecord":
                continue
            code = record.findtext("DescriptorUI")
            trees = [node.text for node in record.findall("TreeNumberList/TreeNumber")]
            kinds = set()
            if any(t.startswith("C") for t in trees):
                kinds.add("Symptom" if any(t.startswith("C23.888") for t in trees) else "Disease")
            if any(t.startswith("A") for t in trees):
                kinds.add("Anatomy")
            if any(t.startswith("D") for t in trees):
                kinds.add("Drug")
            if any(t.startswith("E") for t in trees):
                kinds.add("MedicalProcedure")
            label = record.findtext("DescriptorName/String")
            aliases = sorted(
                {node.text for node in record.findall("ConceptList/Concept/TermList/Term/String") if node.text}
            )
            terms[code] = {
                "label": label,
                "aliases": aliases,
                "entity_types": sorted(kinds),
                "tree_numbers": trees,
                "definition": record.findtext("ConceptList/Concept[@PreferredConceptYN='Y']/ScopeNote", ""),
                "source_uri": f"https://id.nlm.nih.gov/mesh/2026/{code}",
                "alias_provenance": [{"language": "en", "source": "NLM MeSH 2026", "clinical_reviewed": False}],
                "type_mapping_status": "COARSE_TREE_CANDIDATE_ONLY",
                "vi_aliases": [],
            }
            record.clear()
    wikidata_blocker = None
    try:
        wd_policy = fetch("https://www.wikidata.org/wiki/Wikidata:Licensing", "wikidata-licence.html")
        if "CC0" not in wd_policy.read_text(encoding="utf-8"):
            raise RuntimeError("CC0 policy notice missing")
        query = """SELECT ?item ?mesh ?label WHERE { ?item <http://www.wikidata.org/prop/direct/P486> ?mesh;
            <http://www.w3.org/2000/01/rdf-schema#label> ?label. FILTER(LANG(?label)="vi") } LIMIT 5000"""
        path = root / "wikidata-vi.json"
        if not path.exists():
            response = session.get(
                "https://query.wikidata.org/sparql", params={"query": query, "format": "json"}, timeout=45
            )
            response.raise_for_status()
            path.write_text(json.dumps(response.json(), ensure_ascii=False), encoding="utf-8")
        receipts.append(
            {
                "url": "https://query.wikidata.org/sparql",
                "query": query,
                "path": str(path),
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
        )
        for row in json.loads(path.read_text(encoding="utf-8"))["results"]["bindings"]:
            code, alias = row["mesh"]["value"], row["label"]["value"]
            if code in terms:
                terms[code]["vi_aliases"].append(alias)
                terms[code]["alias_provenance"].append(
                    {
                        "language": "vi",
                        "alias": alias,
                        "source_uri": row["item"]["value"],
                        "license_id": "CC0-1.0",
                        "clinical_reviewed": False,
                    }
                )
    except (requests.RequestException, ValueError, RuntimeError) as exc:
        wikidata_blocker = type(exc).__name__ + ": " + str(exc)[:200]
    payload = {
        "namespace": "MESH",
        "version": "2026",
        "rights_verified": True,
        "aliases_reviewed": False,
        "serving_enabled": False,
        "license_id": "NLM-MESH-TERMS",
        "attribution": "Source: NLM MeSH 2026; no NLM endorsement. Fixed 2026 release, not a claim of latest data. MTMS translations are not imported.",
        "terms": terms,
        "sha256": sha256(json.dumps(terms, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "retrieved_at": datetime.now(UTC).isoformat(),
        "receipts": receipts,
        "wikidata_blocker": wikidata_blocker,
    }
    target = root / "draft-registry.json"
    target.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    result = {
        "terms": len(terms),
        "english_aliases": sum(len(t["aliases"]) for t in terms.values()),
        "vietnamese_aliases": sum(len(t["vi_aliases"]) for t in terms.values()),
        "coarse_type_counts": dict(Counter(kind for term in terms.values() for kind in term["entity_types"])),
        "clinical_approvals": 0,
        "serving_enabled": False,
        "registry_path": str(target),
        "wikidata_blocker": wikidata_blocker,
    }
    receipt_path = root / "result.json"
    receipt_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    kg_task(
        "KG-002",
        "BLOCKED",
        evidence=[str(target), str(receipt_path), *[r["path"] for r in receipts]],
        details={**result, "blocker_type": "EXPERT_REVIEW"},
        blockers=[
            "Source-authored terminology and licence receipts imported for draft use. Independent bilingual alias/type review remains required; no clinical approval is inferred from public reuse rights."
        ],
    )
    update_graph_checkpoint(
        draft_terminology_registry=str(target), ontology_entity_linking="LICENSED_MESH_DRAFT_IMPORTED_REVIEW_REQUIRED"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
