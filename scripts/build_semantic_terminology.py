"""Build real BGE-M3 terminology candidate vectors from the licensed, fixed source release."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from medical_ai.rag.infrastructure.embeddings.bge_m3 import BgeM3Embedding
from scripts.project_status import record_task


def main():
    import torch

    torch.set_num_threads(4)
    terms_path = Path("artifacts/ontology/mesh2026/draft-registry.json")
    payload = json.loads(terms_path.read_text(encoding="utf-8"))
    if not payload["rights_verified"]:
        raise PermissionError("Term source reuse rights unverified")
    source_sha = sha256(json.dumps(payload["terms"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if source_sha != payload["sha256"]:
        raise ValueError("Term payload changed")
    root = Path("artifacts/ontology/mesh2026/semantic-bge-m3-v2")
    root.mkdir(parents=True, exist_ok=True)
    codes = sorted(code for code, term in payload["terms"].items() if term["entity_types"])
    embeddings = BgeM3Embedding(model_name="artifacts/models/bge-m3")
    embeddings._load_model().max_seq_length = 256
    plan = {
        "terms_sha256": source_sha,
        "codes_sha256": sha256(json.dumps(codes).encode()).hexdigest(),
        "model_manifest_sha256": sha256(Path("artifacts/evidence/rag_models.json").read_bytes()).hexdigest(),
        "sequence_limit": 256,
    }
    plan_path = root / "build-plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Partial index belongs to a different source/model")
    plan_path.write_text(json.dumps(plan, indent=2))
    record_task(
        "kg_semantic_term_index",
        "IN_PROGRESS",
        acceptance=["Every vector shard validates before final assembly", "No corpus/assertion approval"],
        evidence=[str(plan_path)],
    )
    shards = root / "shards"
    shards.mkdir(exist_ok=True)
    for start in range(0, len(codes), 256):
        texts = []
        for code in codes[start : start + 256]:
            term = payload["terms"][code]
            texts.append(
                term["label"]
                + ". "
                + "; ".join([*term.get("aliases", [])[:3], *term.get("vi_aliases", [])[:2]])
                + ". "
                + term.get("definition", "")[:700]
            )
        shard = shards / f"{start:06d}.npy"
        if shard.exists():
            batch = np.load(shard, allow_pickle=False)
        else:
            batch = np.asarray(embeddings.embed_documents(texts), dtype=np.float32)
            np.save(shard, batch, allow_pickle=False)
        if (
            len(batch) != len(texts)
            or not np.isfinite(batch).all()
            or not np.allclose(np.linalg.norm(batch, axis=1), 1, atol=0.01)
        ):
            raise ValueError("Invalid term vector shard")
        (root / "progress.json").write_text(
            json.dumps({"completed": min(start + 256, len(codes)), "total": len(codes)})
        )
        print(f"Term vectors {min(start + 256, len(codes))}/{len(codes)}", flush=True)
    first = np.load(shards / "000000.npy", allow_pickle=False, mmap_mode="r")
    array = np.lib.format.open_memmap(
        root / "vectors.npy", mode="w+", dtype=np.float32, shape=(len(codes), first.shape[1])
    )
    for start in range(0, len(codes), 256):
        batch = np.load(shards / f"{start:06d}.npy", allow_pickle=False)
        array[start : start + len(batch)] = batch
    array.flush()
    manifest = {
        "codes": codes,
        "terms_sha256": source_sha,
        "model": "artifacts/models/bge-m3",
        "sequence_limit": 256,
        "embedding_dimension": int(array.shape[1]),
        "vectors_sha256": sha256((root / "vectors.npy").read_bytes()).hexdigest(),
        "source_path": str(terms_path),
        "corpus_approval_granted": False,
        "clinical_approvals": 0,
        "model_assets_manifest_sha256": sha256(Path("artifacts/evidence/rag_models.json").read_bytes()).hexdigest(),
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    record_task(
        "kg_semantic_term_index",
        "COMPLETED",
        acceptance=["Real normalized BGE-M3 term vectors bind source/model hashes", "No corpus/assertion approval"],
        evidence=[str(path)],
        details={"terms": len(codes), "dimensions": int(array.shape[1]), "clinical_approvals": 0},
    )
    print(json.dumps({"terms": len(codes), "path": str(root)}), flush=True)


if __name__ == "__main__":
    main()
