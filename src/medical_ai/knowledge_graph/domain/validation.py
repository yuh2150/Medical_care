from hashlib import sha256

from medical_ai.knowledge_graph.domain.models import Assertion


def validate_evidence(assertion: Assertion, chunk, document, *, serving=False):
    evidence = assertion.evidence
    start, end = evidence.start - chunk.start_offset, evidence.end - chunk.start_offset
    if (
        document is None
        or evidence.tenant_id != chunk.tenant_id
        or chunk.tenant_id != document.tenant_id
        or evidence.document_id != chunk.document_id
        or document.document_id != chunk.document_id
        or evidence.chunk_id != chunk.chunk_id
        or evidence.document_version != document.governance.version
        or evidence.approval_revision != document.governance.approval_revision
        or sha256(chunk.text.encode()).hexdigest() != evidence.chunk_sha256
        or evidence.pipeline_version != chunk.metadata.get("pipeline_version")
        or evidence.source_uri != (chunk.metadata.get("publisher_url") or document.raw_uri)
        or evidence.license_id in {"UNKNOWN", "PENDING_PERMISSION"}
        or evidence.license_id != chunk.metadata.get("license_id")
        or not 0 <= start < end <= len(chunk.text)
        or chunk.text[start:end] != evidence.quote
    ):
        return False
    return not serving or (
        document.governance.is_retrievable()
        and assertion.review_status == "approved"
        and assertion.polarity == "ASSERTED"
    )
