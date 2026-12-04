from __future__ import annotations

import json
from hashlib import sha256
from pathlib import PurePosixPath
from uuid import NAMESPACE_URL, uuid5

from medical_ai.application.ports import ObjectStorePort
from medical_ai.documents.domain.models import DocumentAnalysis


class ObjectDocumentAnalysisStore:
    def __init__(self, object_store: ObjectStorePort, *, prefix: str = "document-analysis") -> None:
        self._object_store = object_store
        self._prefix = prefix.strip("/")

    def put_source(self, *, tenant_id: str, document_id: str, source_name: str,
                   content: bytes, content_type: str) -> str:
        safe_name = PurePosixPath(source_name.replace("\\", "/")).name
        return self._object_store.put_bytes(
            content, f"{self._namespace(tenant_id)}/{document_id}/source/{safe_name}",
            content_type=content_type,
        )

    def put(self, analysis: DocumentAnalysis) -> str:
        key = self._analysis_key(analysis.tenant_id, analysis.document_id)
        payload = analysis.model_dump(mode="json", exclude={"analysis_artifact_uri"})
        return self._object_store.put_bytes(
            json.dumps(payload, ensure_ascii=True, sort_keys=True).encode(),
            key, content_type="application/json",
        )

    def get(self, *, tenant_id: str, document_id: str) -> DocumentAnalysis | None:
        uri = self._object_store.uri_for_key(self._analysis_key(tenant_id, document_id))
        if not self._object_store.exists(uri):
            return None
        payload = json.loads(self._object_store.get_bytes(uri))
        expected_id = str(uuid5(
            NAMESPACE_URL,
            f"medical-document:{tenant_id}:{payload.get('content_hash', '')}",
        ))
        if (
            payload.get("tenant_id") != tenant_id
            or payload.get("document_id") != document_id
            or expected_id != document_id
            or payload.get("artifact_revision") != 1
            or not self._object_store.exists(str(payload.get("source_artifact_uri", "")))
        ):
            return None
        return DocumentAnalysis.model_validate({**payload, "analysis_artifact_uri": uri})

    def _namespace(self, tenant_id: str) -> str:
        tenant_hash = sha256(tenant_id.encode()).hexdigest()
        return f"{self._prefix}/{tenant_hash}"

    def _analysis_key(self, tenant_id: str, document_id: str) -> str:
        return f"{self._namespace(tenant_id)}/{document_id}/analysis-v1.json"
