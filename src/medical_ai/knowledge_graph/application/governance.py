from medical_ai.knowledge_graph.domain.validation import validate_evidence


class AssertionGovernance:
    def __init__(self, repository, documents):
        self.repository, self.documents = repository, documents

    def transition(self, *, principal, assertion_id, expected_revision, action):
        required = "kg:submit" if action == "submit" else "kg:review"
        if required not in principal.scopes or principal.credential_type != "jwt":
            raise PermissionError("Personal JWT and assertion-specific scope required")

        def evidence_current(assertion):
            doc = self.documents.get_document(document_id=assertion.evidence.document_id)
            chunks = self.documents.get_chunks(chunk_ids=[assertion.evidence.chunk_id])
            if not chunks or doc is None or not doc.governance.is_retrievable():
                return False
            return validate_evidence(assertion, chunks[0], doc)

        return self.repository.transition(
            tenant_id=principal.tenant_id,
            assertion_id=assertion_id,
            expected_revision=expected_revision,
            action=action,
            actor_id=principal.subject,
            roles=principal.roles,
            evidence_valid=evidence_current,
        )
