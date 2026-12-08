from __future__ import annotations

from enum import StrEnum
from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EntityType(StrEnum):
    DISEASE = "Disease"
    SYMPTOM = "Symptom"
    DRUG = "Drug"
    TREATMENT = "Treatment"
    RISK_FACTOR = "RiskFactor"
    ANATOMY = "Anatomy"
    PROCEDURE = "MedicalProcedure"


class Predicate(StrEnum):
    HAS_SYMPTOM = "HAS_SYMPTOM"
    TREATS = "TREATS"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    CONTRAINDICATED_FOR = "CONTRAINDICATED_FOR"
    HAS_RISK_FACTOR = "HAS_RISK_FACTOR"


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Mention(Record):
    surface: str = Field(min_length=1, max_length=512)
    entity_type: EntityType
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    extractor_revision: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_span(self):
        if self.end <= self.start or self.end - self.start != len(self.surface):
            raise ValueError("Invalid exact mention offsets")
        return self


class Concept(Record):
    concept_id: str
    tenant_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    entity_type: EntityType
    namespace: str = "LOCAL"
    ontology_version: str = "draft-local-v1"
    linking_status: str = "NIL"

    @model_validator(mode="after")
    def namespace_matches(self):
        if not self.concept_id.startswith(self.namespace + ":"):
            raise ValueError("Concept cannot impersonate another namespace")
        if self.namespace == "LOCAL" and self.linking_status != "NIL":
            raise ValueError("Local identity is not a verified ontology link")
        return self


class Evidence(Record):
    tenant_id: str = Field(min_length=1)
    document_id: str
    document_version: str
    approval_revision: int = Field(ge=0)
    chunk_id: str
    chunk_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str = Field(min_length=1)
    source_uri: str
    license_id: str = Field(min_length=1)
    pipeline_version: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_span(self):
        if self.end - self.start != len(self.quote):
            raise ValueError("Evidence quote offsets mismatch")
        return self


class Assertion(Record):
    assertion_id: str
    subject: Concept
    predicate: Predicate
    object: Concept
    evidence: Evidence
    polarity: str = Field(default="ASSERTED", pattern="^(ASSERTED|NEGATED|UNCERTAIN)$")
    context: str = ""
    context_cues: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    extractor_revision: str
    review_status: str = Field(default="draft", pattern="^(draft|pending_review|approved|rejected|revoked)$")
    review_revision: int = Field(default=0, ge=0)
    creator_id: str = "local-extractor"

    @model_validator(mode="after")
    def validate_semantics(self):
        if any(cue not in self.evidence.quote for cues in self.context_cues.values() for cue in cues):
            raise ValueError("Context cue must be an exact evidence substring")
        if len({self.subject.tenant_id, self.object.tenant_id, self.evidence.tenant_id}) != 1:
            raise ValueError("Cross-tenant assertion")
        domain, target = self.subject.entity_type, self.object.entity_type
        allowed = {
            Predicate.HAS_SYMPTOM: ({EntityType.DISEASE}, {EntityType.SYMPTOM}),
            Predicate.TREATS: ({EntityType.DRUG, EntityType.TREATMENT, EntityType.PROCEDURE}, {EntityType.DISEASE}),
            Predicate.HAS_RISK_FACTOR: ({EntityType.DISEASE}, {EntityType.RISK_FACTOR}),
            Predicate.CONTRAINDICATED_FOR: (
                {EntityType.DRUG, EntityType.TREATMENT, EntityType.PROCEDURE},
                {EntityType.DISEASE},
            ),
        }
        if self.predicate in allowed and (
            domain not in allowed[self.predicate][0] or target not in allowed[self.predicate][1]
        ):
            raise ValueError("Relation domain/range violation")
        if self.subject.concept_id == self.object.concept_id:
            raise ValueError("Self-loop assertion is not supported")
        return self


def identity(*parts: str) -> str:
    return sha256("\0".join(parts).encode()).hexdigest()


class GraphScope(Record):
    tenant_id: str = Field(min_length=1)
    snapshot_id: str = Field(min_length=1)
    lane: str = Field(default="serving", pattern="^(serving|draft_research)$")
    max_hops: int = Field(default=1, ge=1, le=2)
    limit: int = Field(default=30, ge=1, le=100)
    document_ids: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def scope_bounds(self):
        if self.document_ids is not None and (not self.document_ids or len(self.document_ids) > 20):
            raise ValueError("Document scope must be bounded and nonempty")
        return self


class GraphSnapshot(Record):
    scope: GraphScope
    corpus_manifest_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    schema_version: str = "medical-graph-v1"
    extractor_revision: str = Field(min_length=1)
    ontology_versions: dict[str, str]
    ontology_content_sha256: dict[str, str] = Field(default_factory=dict)
    activation_revision: int = Field(default=0, ge=0)
    status: str = Field(default="building", pattern="^(building|ready|active|retired)$")
    clinical_approval_granted: bool = False

    @model_validator(mode="after")
    def no_implicit_approval(self):
        if self.clinical_approval_granted:
            raise ValueError("Snapshot activation cannot grant clinical approval")
        return self
