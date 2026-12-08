"""Download pinned, license-checked local NER assets; no provider inference."""

import importlib.metadata
import json
from hashlib import sha256
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def main():
    root = Path("artifacts/models/gliner-multi-v2.1")
    api = HfApi()
    info = api.model_info("urchade/gliner_multi-v2.1")
    license_id = (info.card_data.to_dict() if info.card_data else {}).get("license")
    if license_id != "apache-2.0":
        raise PermissionError("Model licence not verified")
    snapshot_download(
        info.id,
        revision=info.sha,
        local_dir=root,
        allow_patterns=["*.json", "*.bin", "*.safetensors", "*.model", "*.txt", "README.md"],
    )
    config = json.loads((root / "gliner_config.json").read_text())
    encoder = config["model_name"]
    enc_info = api.model_info(encoder)
    # GLiNER includes encoder weights; its tokenizer/config still use the original model identifier.
    encoder_path = snapshot_download(
        encoder,
        revision="main",
        allow_patterns=[
            "config.json",
            "tokenizer*",
            "special_tokens_map.json",
            "spm.model",
            "sentencepiece*",
            "vocab.*",
        ],
    )
    if Path(encoder_path).name != enc_info.sha:
        raise ValueError("Encoder revision changed while fetching; retry explicit pin verification")
    payload = {
        "model": info.id,
        "revision": info.sha,
        "license": license_id,
        "encoder": encoder,
        "encoder_revision": enc_info.sha,
        "encoder_files": [
            {"path": str(p), "sha256": sha256(p.read_bytes()).hexdigest()}
            for p in Path(encoder_path).rglob("*")
            if p.is_file()
        ],
        "packages": {name: importlib.metadata.version(name) for name in ["gliner", "neo4j"]},
        "files": [
            {"path": str(p), "sha256": sha256(p.read_bytes()).hexdigest()}
            for p in sorted(root.rglob("*"))
            if p.is_file() and ".cache" not in p.parts
        ],
    }
    path = Path("artifacts/evidence/knowledge_graph/model_assets.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"model": info.id, "revision": info.sha, "license": license_id, "encoder": encoder}), flush=True)


if __name__ == "__main__":
    main()
