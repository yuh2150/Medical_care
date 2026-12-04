from __future__ import annotations

from medical_ai.patients.domain import PatientContextProjection


class SyntheticPatientContextAdapter:
    """In-memory demo adapter. It is deliberately not a patient system of record."""

    def __init__(self, records: list[PatientContextProjection]) -> None:
        self._records = {(item.tenant_id, item.patient_id): item for item in records}

    def get(self, *, tenant_id: str, patient_id: str) -> PatientContextProjection | None:
        return self._records.get((tenant_id, patient_id))
