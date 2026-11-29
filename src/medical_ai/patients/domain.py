from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field


class PatientProvenance(BaseModel):
    source: str
    source_revision: str
    license: str
    synthetic: bool = True
    dataset_version: str | None = None


class PatientReference(BaseModel):
    patient_id: str
    tenant_id: str


class PatientProfile(BaseModel):
    reference: PatientReference
    demographics: dict[str, str | int | None] = Field(default_factory=dict)


class PatientMedicalHistory(BaseModel):
    conditions: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)


class PatientSocialContext(BaseModel):
    fields: dict[str, str | int | bool | None] = Field(default_factory=dict)


class PatientEncounterSummary(BaseModel):
    text: str
    synthetic_unverified: bool = True


class PatientContextProjection(BaseModel):
    patient_id: str
    tenant_id: str
    owner_subject: str
    assigned_subjects: set[str] = Field(default_factory=set, exclude=True)
    demographics: dict[str, str | int | None] = Field(default_factory=dict)
    medical_history: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    social_context: dict[str, str | int | bool | None] = Field(default_factory=dict)
    encounter_summaries: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    provenance: PatientProvenance


@dataclass(frozen=True, slots=True)
class PatientAccessDecision:
    allowed: bool
    reason_code: str


class PatientContextPort(Protocol):
    def get(self, *, tenant_id: str, patient_id: str) -> PatientContextProjection | None: ...


ALLOWED_PURPOSES = frozenset({"care_summary", "medical_knowledge", "appointment_booking"})


def authorize_patient_access(
    *, projection: PatientContextProjection, tenant_id: str, subject: str | None,
    roles: set[str], scopes: set[str], purpose: str | None,
) -> PatientAccessDecision:
    if projection.tenant_id != tenant_id:
        return PatientAccessDecision(False, "cross_tenant_denied")
    if purpose not in ALLOWED_PURPOSES:
        return PatientAccessDecision(False, "purpose_denied")
    if "patient:read" not in scopes:
        return PatientAccessDecision(False, "scope_denied")
    if subject == projection.owner_subject:
        return PatientAccessDecision(True, "self_access")
    if subject in projection.assigned_subjects and roles.intersection({"clinician", "service"}):
        return PatientAccessDecision(True, "assigned_care_team")
    if "admin" in roles and "patient:read:any" in scopes:
        return PatientAccessDecision(True, "tenant_admin")
    return PatientAccessDecision(False, "relationship_denied")


def build_safe_summary(projection: PatientContextProjection) -> dict[str, object]:
    """Build a deterministic extractive summary; never infer diagnoses or treatment."""
    facts: list[str] = []
    if projection.medical_history:
        facts.append("Recorded history: " + "; ".join(projection.medical_history[:5]))
    if projection.medications:
        facts.append("Recorded medications: " + "; ".join(projection.medications[:5]))
    if projection.allergies:
        facts.append("Recorded allergies: " + "; ".join(projection.allergies[:5]))
    return {
        "summary": "\n".join(facts) if facts else "No structured clinical facts are available.",
        "missing_fields": projection.missing_fields,
        "source": projection.provenance.model_dump(),
        "limitations": (
            "Structured synthetic data only; unverified, incomplete, not a diagnosis, and requires clinical review. "
            "Free-text encounter narratives are excluded from automated summaries."
        ),
        "clinical_review_status": "required_before_clinical_use",
    }
