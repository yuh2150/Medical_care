from __future__ import annotations

import json
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Any

from medical_ai.application.ports import ObjectStorePort
from medical_ai.rag.application.ports import DocumentStoragePort


class S3RagDocumentStorage(DocumentStoragePort):
    """Immutable raw and normalized artifacts on the shared S3/MinIO adapter."""

    def __init__(self, object_store: ObjectStorePort, *, prefix: str = "rag") -> None:
        self._object_store = object_store
        self._prefix = prefix.strip("/")

    def put_raw(self, *, document_id: str, source_name: str, content: bytes, content_type: str | None) -> str:
        safe_name = PurePosixPath(source_name.replace("\\", "/")).name
        return self._object_store.put_bytes(
            content,
            f"{self._prefix}/raw/{document_id}/{safe_name}",
            content_type=content_type or "application/octet-stream",
        )

    def raw_uri_for(self, *, document_id: str, source_name: str) -> str:
        safe_name = PurePosixPath(source_name.replace("\\", "/")).name
        return self._object_store.uri_for_key(f"{self._prefix}/raw/{document_id}/{safe_name}")

    def put_normalized(self, *, document_id: str, payload: dict[str, Any]) -> str:
        return self._object_store.put_bytes(
            json.dumps(payload, ensure_ascii=True, sort_keys=True).encode("utf-8"),
            f"{self._prefix}/normalized/{document_id}.json",
            content_type="application/json",
        )

    def normalized_uri_for(self, *, document_id: str) -> str:
        return self._object_store.uri_for_key(f"{self._prefix}/normalized/{document_id}.json")

    def get_raw(self, uri: str) -> bytes:
        return self._object_store.get_bytes(uri)

    def exists(self, uri: str) -> bool:
        return self._object_store.exists(uri)

    def inventory_raw_keys(self, *, document_id: str, limit: int = 1000) -> tuple[list[str], bool]:
        return self._object_store.list_rag_document_keys(document_id=document_id, limit=limit)

    def sha256_raw_bounded(self, uri: str) -> str | None:
        return self._object_store.sha256_uri_bounded(uri)

    def _manifest_uri(self, tenant_id: str, document_id: str) -> str:
        tenant_key = sha256(tenant_id.encode()).hexdigest()
        return self._object_store.uri_for_key(f"rag/managed/{tenant_key}/{document_id}.json")

    def managed_manifest(self, *, tenant_id: str, document_id: str) -> dict | None:
        uri = self._manifest_uri(tenant_id, document_id)
        if not self._object_store.exists(uri):
            return None
        return json.loads(self._object_store.get_bytes(uri))

    def put_managed_manifest(self, *, tenant_id: str, document_id: str, manifest: dict) -> None:
        tenant_key = sha256(tenant_id.encode()).hexdigest()
        self._object_store.put_bytes(json.dumps(manifest).encode(),
            f"rag/managed/{tenant_key}/{document_id}.json", content_type="application/json")

    def delete_managed_artifacts(self, *, tenant_id: str, document_id: str, source_name: str | None) -> None:
        # Keys are derived from a verified manifest, never supplied by the API caller.
        if source_name:
            self._object_store.delete(self.raw_uri_for(document_id=document_id, source_name=source_name))
        self._object_store.delete(self.normalized_uri_for(document_id=document_id))
        self._object_store.delete(self._manifest_uri(tenant_id, document_id))
