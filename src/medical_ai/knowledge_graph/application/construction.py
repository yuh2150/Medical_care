from hashlib import sha256

from medical_ai.knowledge_graph.domain.models import Evidence
from medical_ai.knowledge_graph.domain.validation import validate_evidence


class GraphBuilder:
    def __init__(self, *, ner, normalizer, relations, repository, projection, documents):
        self.ner, self.normalizer, self.relations = ner, normalizer, relations
        self.repository, self.projection, self.documents = repository, projection, documents

    def build(self, *, scope, document_ids, progress=None, mention_sink=None):
        counts = {"documents": 0, "chunks": 0, "mentions": 0, "assertions": 0, "rejected": 0}
        concepts, built_ids = {}, set()
        for document_id in document_ids:
            document = self.documents.get_document(document_id=document_id)
            if document is None or document.tenant_id != scope.tenant_id:
                raise PermissionError("Graph construction document scope invalid")
            if scope.lane == "serving" and not document.governance.is_retrievable():
                raise PermissionError("Draft corpus cannot enter serving graph")
            chunks = self.documents.list_document_chunks(tenant_id=scope.tenant_id, document_id=document_id)
            for chunk in chunks:
                counts["chunks"] += 1
                mentions = [
                    m
                    for m in self.ner.extract(chunk.text)
                    if 0 <= m.start < m.end <= len(chunk.text) and chunk.text[m.start : m.end] == m.surface
                ]
                linked = [self.normalizer.link(m, tenant_id=scope.tenant_id, context=chunk.text) for m in mentions]
                counts["mentions"] += len(mentions)
                if mention_sink:
                    for mention, concept in zip(mentions, linked, strict=True):
                        mention_sink(
                            {
                                "chunk_id": chunk.chunk_id,
                                "document_id": document_id,
                                "chunk_start_offset": chunk.start_offset,
                                "chunk_sha256": sha256(chunk.text.encode()).hexdigest(),
                                "prediction": mention.model_dump(mode="json"),
                                "local_concept_id": concept.concept_id,
                                "clinical_gold_annotation": None,
                                "independent_reviewer": None,
                            }
                        )
                concepts.update({c.concept_id: c for c in linked})
                evidence = Evidence(
                    tenant_id=scope.tenant_id,
                    document_id=document_id,
                    document_version=document.governance.version,
                    approval_revision=document.governance.approval_revision,
                    chunk_id=chunk.chunk_id,
                    chunk_sha256=sha256(chunk.text.encode()).hexdigest(),
                    start=chunk.start_offset,
                    end=chunk.end_offset,
                    quote=chunk.text,
                    source_uri=chunk.metadata.get("publisher_url") or document.raw_uri,
                    license_id=chunk.metadata.get("license_id", "UNKNOWN"),
                    pipeline_version=chunk.metadata["pipeline_version"],
                )
                for assertion in self.relations.extract(chunk.text, mentions, linked, evidence):
                    if not validate_evidence(assertion, chunk, document):
                        counts["rejected"] += 1
                        continue
                    self.repository.put(assertion)
                    built_ids.add(assertion.assertion_id)
                    counts["assertions"] += 1
            counts["documents"] += 1
            if progress:
                progress(dict(counts))
        self.projection.project_concepts(scope=scope, concepts=list(concepts.values()))
        assertions = [a for key in sorted(built_ids) if (a := self.repository.get(scope.tenant_id, key)) is not None]
        if scope.lane == "serving":
            ready = []
            for assertion in assertions:
                doc = self.documents.get_document(document_id=assertion.evidence.document_id)
                chunks = self.documents.get_chunks(chunk_ids=[assertion.evidence.chunk_id])
                if chunks and validate_evidence(assertion, chunks[0], doc, serving=True):
                    ready.append(assertion)
            assertions = ready
        self.projection.project(scope=scope, assertions=assertions)
        return counts, list(concepts.values()), assertions
