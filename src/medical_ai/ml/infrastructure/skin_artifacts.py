from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256

from medical_ai.application.ports import ObjectStorePort


class SkinArtifactStore:
    def __init__(self, object_store: ObjectStorePort, *, prefix: str = "skin-analysis",
                 retention_days: int = 30) -> None:
        if retention_days < 1:
            raise ValueError("Artifact retention must be positive")
        self._object_store = object_store
        self._prefix = prefix.strip("/")
        self._retention = timedelta(days=retention_days)

    def put_gradcam(self, *, tenant_id: str, inference_id: str, image_hash: str,
                    model_hash: str, png: bytes) -> str:
        artifact_id = sha256(
            f"{tenant_id}:{inference_id}:{image_hash}:{model_hash}".encode()
        ).hexdigest()[:32]
        namespace = self._namespace(tenant_id)
        image_uri = self._object_store.put_bytes(
            png, f"{namespace}/{artifact_id}/gradcam.png", content_type="image/png",
        )
        created_at = datetime.now(UTC)
        self._object_store.put_bytes(
            json.dumps({
                "artifact_id": artifact_id,
                "tenant_hash": sha256(tenant_id.encode()).hexdigest(),
                "inference_id": inference_id,
                "image_hash": image_hash,
                "model_hash": model_hash,
                "revision": 1,
                "image_uri": image_uri,
                "created_at": created_at.isoformat(),
                "expires_at": (created_at + self._retention).isoformat(),
            }, sort_keys=True).encode(),
            f"{namespace}/{artifact_id}/metadata.json", content_type="application/json",
        )
        return artifact_id

    def get_gradcam(self, *, tenant_id: str, artifact_id: str) -> bytes | None:
        if len(artifact_id) != 32 or any(value not in "0123456789abcdef" for value in artifact_id):
            return None
        namespace = self._namespace(tenant_id)
        metadata_uri = self._object_store.uri_for_key(f"{namespace}/{artifact_id}/metadata.json")
        if not self._object_store.exists(metadata_uri):
            return None
        metadata = json.loads(self._object_store.get_bytes(metadata_uri))
        if (
            metadata.get("artifact_id") != artifact_id
            or metadata.get("tenant_hash") != sha256(tenant_id.encode()).hexdigest()
            or metadata.get("revision") != 1
        ):
            return None
        expires_at = metadata.get("expires_at")
        if not isinstance(expires_at, str) or datetime.fromisoformat(expires_at) <= datetime.now(UTC):
            return None
        image_uri = metadata.get("image_uri")
        return self._object_store.get_bytes(image_uri) if isinstance(image_uri, str) else None

    def delete_gradcam(self, *, tenant_id: str, artifact_id: str) -> bool:
        if len(artifact_id) != 32 or any(value not in "0123456789abcdef" for value in artifact_id):
            return False
        namespace = self._namespace(tenant_id)
        metadata_uri = self._object_store.uri_for_key(f"{namespace}/{artifact_id}/metadata.json")
        if not self._object_store.exists(metadata_uri):
            return False
        metadata = json.loads(self._object_store.get_bytes(metadata_uri))
        if metadata.get("tenant_hash") != sha256(tenant_id.encode()).hexdigest():
            return False
        image_uri = metadata.get("image_uri")
        if isinstance(image_uri, str):
            self._object_store.delete(image_uri)
        self._object_store.delete(metadata_uri)
        return True

    def revision_valid(self, *, tenant_id: str, artifact_id: str, revision: int) -> bool:
        return revision == 1 and self.get_gradcam(tenant_id=tenant_id, artifact_id=artifact_id) is not None

    def _namespace(self, tenant_id: str) -> str:
        return f"{self._prefix}/{sha256(tenant_id.encode()).hexdigest()}"
