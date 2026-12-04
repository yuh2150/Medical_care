from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from .metadata_store import MetadataStore


class LocalMetadataStore(MetadataStore):
    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, namespace: str, key: str) -> Path:
        safe_namespace = namespace.strip("/") or "default"
        safe_key = key.strip("/")
        return self.root_dir / safe_namespace / f"{safe_key}.json"

    def put(self, namespace: str, key: str, payload: Dict[str, Any]) -> None:
        path = self._path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get(self, namespace: str, key: str) -> Optional[Dict[str, Any]]:
        path = self._path(namespace, key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
