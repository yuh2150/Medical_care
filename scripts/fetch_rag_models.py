"""Fetch pinned real BGE embedding/reranker weights for isolated integration."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main() -> None:
    output = Path("artifacts/evidence/rag_models.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    models = []
    api = HfApi()
    for name in ("BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"):
        info = api.model_info(name)
        revision = info.sha
        files = api.list_repo_files(name, revision=revision)
        weight = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        allowed = [f for f in files if "/" not in f and (f.endswith((".json", ".txt", ".model")) or f == weight)]
        allowed += [f for f in files if f.startswith("1_Pooling/")]
        path = snapshot_download(
            name, revision=revision, allow_patterns=allowed, local_dir=f"artifacts/models/{name.split('/')[-1]}"
        )
        models.append(
            {
                "model": name,
                "revision": revision,
                "path": str(path),
                "files": allowed,
                "license": getattr(info.card_data, "license", None),
            }
        )
        output.write_text(json.dumps(models, indent=2), encoding="utf-8")
        print(f"Downloaded {name} @ {revision}", flush=True)


if __name__ == "__main__":
    main()
