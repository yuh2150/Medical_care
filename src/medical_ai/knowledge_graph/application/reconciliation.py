"""Operator-side durable outbox reconciliation. Never registered as an Agent tool."""

from medical_ai.knowledge_graph.domain.validation import validate_evidence


class ProjectionOutboxWorker:
    def __init__(self, *, repository, projection, documents):
        self.repository, self.projection, self.documents = repository, projection, documents

    def drain(self, *, tenant_id, limit=100):
        if not tenant_id or not 1 <= limit <= 100:
            raise ValueError("Invalid projection job budget")

        def handle(action, document_id):
            if action not in {"upsert", "refresh", "retire"}:
                raise RuntimeError("Unknown projection outbox action")
            scopes = self.repository.projection_scopes(tenant_id, self.projection.lane)
            if not scopes:
                raise RuntimeError("No eligible registered snapshot; retain event for operator recovery")
            for scope in scopes:
                # Remove stale approvals before re-projecting individually valid current evidence.
                self.projection.retire(tenant_id=tenant_id, document_id=document_id, snapshot_id=scope.snapshot_id)
                if action == "retire":
                    continue
                document = self.documents.get_document(document_id=document_id)
                if document is None or document.tenant_id != tenant_id:
                    continue
                for candidate in self.repository.list(scope):
                    if candidate.evidence.document_id != document_id:
                        continue
                    current = self.repository.get_in_snapshot(scope, candidate.assertion_id)
                    chunks = self.documents.get_chunks(chunk_ids=[candidate.evidence.chunk_id])
                    if (
                        current
                        and chunks
                        and validate_evidence(current, chunks[0], document, serving=scope.lane == "serving")
                    ):
                        self.projection.project(scope=scope, assertions=[current])

        return self.repository.drain(handle, tenant_id=tenant_id, limit=limit)
