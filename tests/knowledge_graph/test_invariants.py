import asyncio
from hashlib import sha256
from types import SimpleNamespace

import pytest

from medical_ai.knowledge_graph.application.extraction import (
    EntityNormalizer,
    ExplicitRelationExtractor,
    OntologyRegistry,
)
from medical_ai.knowledge_graph.domain.models import (
    Assertion,
    Concept,
    EntityType,
    Evidence,
    GraphScope,
    GraphSnapshot,
    Mention,
    Predicate,
)
from medical_ai.knowledge_graph.domain.validation import validate_evidence
from medical_ai.knowledge_graph.infrastructure.postgres import AssertionRepository
from medical_ai.rag.application.graph_retrieval import GraphHybridRetriever, named_rank_fusion
from medical_ai.rag.domain.models import ProcessedQuery, RetrievalCandidate, RetrievalFilters


def assertion():
    text = "Archive alpha associated with archive beta."
    a = Concept(concept_id="LOCAL:a", tenant_id="unit", label="archive alpha", entity_type=EntityType.DISEASE)
    b = Concept(concept_id="LOCAL:b", tenant_id="unit", label="archive beta", entity_type=EntityType.DISEASE)
    ev = Evidence(
        tenant_id="unit",
        document_id="doc",
        document_version="1",
        approval_revision=0,
        chunk_id="chunk",
        chunk_sha256=sha256(text.encode()).hexdigest(),
        start=0,
        end=len(text),
        quote=text,
        source_uri="unit://archive",
        license_id="UNIT_PROTOCOL",
        pipeline_version="unit-v1",
    )
    return Assertion(
        assertion_id="unit-assertion",
        subject=a,
        predicate=Predicate.ASSOCIATED_WITH,
        object=b,
        evidence=ev,
        extractor_revision="unit-v1",
    )


def test_schema_types_and_cross_tenant_domain_validation():
    assert len(EntityType) == 7 and len(Predicate) == 5
    a = assertion()
    data = a.model_dump()
    data.pop("evidence")
    with pytest.raises(ValueError):
        Assertion.model_validate(data)
    with pytest.raises(ValueError, match="Cross-tenant"):
        Assertion.model_validate({**a.model_dump(), "object": a.object.model_copy(update={"tenant_id": "foreign"})})
    with pytest.raises(ValueError, match="domain/range"):
        Assertion.model_validate({**a.model_dump(), "predicate": "TREATS"})


def test_snapshot_never_grants_approval_or_accepts_unbounded_scope():
    with pytest.raises(ValueError):
        GraphScope(tenant_id="unit", snapshot_id="one", max_hops=3)
    with pytest.raises(ValueError):
        GraphScope(tenant_id="unit", snapshot_id="one", document_ids=())
    with pytest.raises(ValueError):
        GraphSnapshot(
            scope=GraphScope(tenant_id="unit", snapshot_id="one"),
            corpus_manifest_sha256="a" * 64,
            extractor_revision="unit",
            ontology_versions={},
            clinical_approval_granted=True,
        )


def test_local_identity_is_not_an_ontology_approval():
    m = Mention(surface="Archive", entity_type="Anatomy", start=2, end=9, confidence=0.8, extractor_revision="unit")
    linked = EntityNormalizer().link(m, tenant_id="unit")
    assert linked.linking_status == "NIL" and linked.concept_id.startswith("LOCAL:")
    assert OntologyRegistry().resolve(namespace="UMLS", version="x", code="invented") is None
    with pytest.raises(ValueError):
        Concept(concept_id="UMLS:a", tenant_id="unit", label="a", entity_type="Drug")


def test_exact_evidence_hash_span_and_source_revision():
    a = assertion()
    ev = a.evidence
    chunk = SimpleNamespace(
        tenant_id="unit",
        document_id="doc",
        chunk_id="chunk",
        text=ev.quote,
        start_offset=0,
        metadata={"pipeline_version": "unit-v1", "license_id": "UNIT_PROTOCOL"},
    )
    doc = SimpleNamespace(
        tenant_id="unit",
        document_id="doc",
        raw_uri="unit://archive",
        governance=SimpleNamespace(version="1", approval_revision=0, is_retrievable=lambda: False),
    )
    assert validate_evidence(a, chunk, doc)
    assert not validate_evidence(a, chunk, doc, serving=True)
    chunk.text += "altered"
    assert not validate_evidence(a, chunk, doc)


def test_repository_idempotency_no_automatic_approval_and_actor_separation():
    repo = AssertionRepository("sqlite://")
    repo.setup()
    a = assertion()
    assert repo.put(a) and not repo.put(a)
    with pytest.raises(ValueError):
        repo.put(a.model_copy(update={"review_status": "approved"}))
    assert repo.get("foreign", a.assertion_id) is None
    submitted = repo.transition(
        tenant_id="unit",
        assertion_id=a.assertion_id,
        expected_revision=0,
        action="submit",
        actor_id="submitter",
        roles={"knowledge_manager"},
        evidence_valid=lambda _: False,
    )
    assert submitted.review_status == "pending_review"
    with pytest.raises(PermissionError):
        repo.transition(
            tenant_id="unit",
            assertion_id=a.assertion_id,
            expected_revision=1,
            action="approve",
            actor_id="submitter",
            roles={"clinical_reviewer"},
            evidence_valid=lambda _: True,
        )
    with pytest.raises(ValueError):
        repo.transition(
            tenant_id="unit",
            assertion_id=a.assertion_id,
            expected_revision=0,
            action="submit",
            actor_id="submitter",
            roles={"knowledge_manager"},
            evidence_valid=lambda _: False,
        )
    assert repo.list(GraphScope(tenant_id="unit", snapshot_id="one")) == []
    assert repo.retire_document("unit", "doc") == 1
    assert repo.get("unit", a.assertion_id) is None


def test_explicit_relations_need_a_source_phrase_not_cooccurrence():
    a = assertion()
    text = a.evidence.quote
    mentions = [
        Mention(
            surface="Archive alpha", start=0, end=13, entity_type="Disease", confidence=0.8, extractor_revision="unit"
        ),
        Mention(
            surface="archive beta", start=30, end=42, entity_type="Disease", confidence=0.8, extractor_revision="unit"
        ),
    ]
    # Offsets come from real string positions in this nonclinical protocol fixture.
    mentions[1] = mentions[1].model_copy(
        update={"start": text.index("archive beta"), "end": text.index("archive beta") + 12}
    )
    found = ExplicitRelationExtractor().extract(text, mentions, [a.subject, a.object], a.evidence)
    assert len(found) == 1 and found[0].review_status == "draft"
    plain = "Archive alpha alongside archive beta."
    assert ExplicitRelationExtractor().extract(plain, mentions, [a.subject, a.object], a.evidence) == []


def test_named_fusion_deduplicates_and_drops_conflicting_identity():
    a = RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")
    assert len(named_rank_fusion({"dense": [a, a], "graph": [a]})) == 1
    from dataclasses import replace

    assert named_rank_fusion({"dense": [a], "graph": [replace(a, tenant_id="foreign")]}) == []


def test_graph_failure_falls_back_to_original_retrieval_without_score_duplication():
    value = RetrievalCandidate(chunk_id="a", document_id="doc", tenant_id="unit", content="archive")

    class Search:
        async def search(self, **kwargs):
            return [value]

    class Fail:
        async def search(self, **kwargs):
            raise RuntimeError("offline")

    engine = GraphHybridRetriever(dense=Search(), sparse=Search(), graph=Fail())
    found = asyncio.run(
        engine.search(
            query=ProcessedQuery("archive", "archive", "archive", "archive"), filters=RetrievalFilters(tenant_id="unit")
        )
    )
    assert len(found) == 1 and found[0].fusion_score == pytest.approx(2 / 21)
