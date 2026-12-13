"""Admin catalog adapter over the canonical ingestion and shared S3 storage.

MongoDB owns display metadata/jobs; this service owns immutable RAG artifacts.
No clinical approval or promotion policy is bypassed by this adapter.
"""
from hashlib import sha256
from pathlib import PurePosixPath

from medical_ai.rag.domain.models import IngestConflict


class ManagedDocuments:
    def __init__(self, rag, repository, storage, index, sparse_index=None):
        self.rag, self.repository, self.storage = rag, repository, storage
        self.index, self.sparse_index = index, sparse_index

    def stage(self, *, tenant_id, document_id, content, mime, filename):
        if self.repository.is_managed_deleted(tenant_id=tenant_id, document_id=document_id):
            raise IngestConflict("Document was deleted")
        checksum = sha256(content).hexdigest()
        current = self.storage.managed_manifest(tenant_id=tenant_id, document_id=document_id)
        source_name = document_id + PurePosixPath(filename).suffix.lower()
        if current and (current["checksum"] != checksum or current["mime_type"] != mime):
            raise IngestConflict("Managed documents are immutable")
        manifest = {"tenant_id": tenant_id, "document_id": document_id,
            "source_name": source_name, "original_name": filename, "checksum": checksum, "mime_type": mime,
            "size": len(content), "storage_key": self.storage.raw_uri_for(
                document_id=document_id, source_name=source_name)}
        # Persist recovery information first, so a partial upload can be deleted.
        self.storage.put_managed_manifest(tenant_id=tenant_id, document_id=document_id, manifest=manifest)
        self.storage.put_raw(document_id=document_id, source_name=source_name, content=content, content_type=mime)
        if self.repository.is_managed_deleted(tenant_id=tenant_id, document_id=document_id):
            self.storage.delete_managed_artifacts(tenant_id=tenant_id, document_id=document_id, source_name=source_name)
            raise IngestConflict("Document was deleted during upload")
        return manifest

    def manifest(self, *, tenant_id, document_id):
        result = self.storage.managed_manifest(tenant_id=tenant_id, document_id=document_id)
        if not result or result["tenant_id"] != tenant_id or result["document_id"] != document_id:
            raise FileNotFoundError("Managed document not found")
        return result

    def download(self, *, tenant_id, document_id):
        if self.repository.is_managed_deleted(tenant_id=tenant_id, document_id=document_id):
            raise FileNotFoundError("Document was deleted")
        manifest = self.manifest(tenant_id=tenant_id, document_id=document_id)
        content = self.storage.get_raw(manifest["storage_key"])
        if sha256(content).hexdigest() != manifest["checksum"]:
            raise ValueError("Document integrity mismatch")
        return content, manifest

    def process(self, *, tenant_id, document_id):
        content, manifest = self.download(tenant_id=tenant_id, document_id=document_id)
        try:
            result = self.rag.ingest(tenant_id=tenant_id, source_name=manifest["source_name"],
                content=content, content_type=manifest["mime_type"], _document_id=document_id,
                source_metadata={"title": manifest["original_name"]})
            return {**manifest, "processing_status": "indexed",
                "approval_status": result.document.governance.approval_status}
        finally:
            # A worker can finish after its lease expires and deletion starts.
            # The DB token is fenced; also scrub late external writes on exit.
            if self.repository.is_managed_deleted(tenant_id=tenant_id, document_id=document_id):
                self._cleanup(tenant_id=tenant_id, document_id=document_id, source_name=manifest["source_name"])

    def delete(self, *, tenant_id, document_id, actor_id):
        manifest = self.storage.managed_manifest(tenant_id=tenant_id, document_id=document_id)
        # A missing manifest is safe only for IDs that have never been indexed,
        # or an already tombstoned managed document after successful cleanup.
        state = self.repository.get_ingest(document_id=document_id)
        retired = self.repository.is_managed_deleted(tenant_id=tenant_id, document_id=document_id)
        if not state and not manifest and not retired:
            return  # Upload failed before creating any external artifact.
        if state and (state.tenant_id != tenant_id or (not manifest and not retired)):
            raise PermissionError("Managed document ownership is required")
        if manifest and (manifest["tenant_id"] != tenant_id or manifest["document_id"] != document_id):
            raise PermissionError("Managed document ownership is required")
        self.repository.retire_managed(tenant_id=tenant_id, document_id=document_id, actor_id=actor_id)
        self._cleanup(tenant_id=tenant_id, document_id=document_id,
            source_name=manifest["source_name"] if manifest else None)

    def _cleanup(self, *, tenant_id, document_id, source_name):
        self.index.delete_document(tenant_id=tenant_id, document_id=document_id)
        if self.sparse_index is not None:
            self.sparse_index.delete_document(tenant_id=tenant_id, document_id=document_id)
        self.storage.delete_managed_artifacts(tenant_id=tenant_id, document_id=document_id,
            source_name=source_name)
