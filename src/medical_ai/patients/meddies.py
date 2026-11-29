from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from medical_ai.patients.domain import PatientContextProjection, PatientProvenance

MEDDIES_SOURCE = "https://huggingface.co/datasets/Meddies/meddies-persona-vie"
MEDDIES_LICENSE = "CC-BY-NC-4.0"
MEDDIES_REVISION = "318ad9e530bfc054b0adf1bb439a8badfe91feb3"


@dataclass(frozen=True, slots=True)
class ImportReport:
    imported: int
    duplicates: int
    missing_required: int
    content_sha256: str


class MeddiesSyntheticImporter:
    """Bounded mapper for approved local Meddies samples; it never downloads data."""

    def import_records(
        self, records: list[dict[str, Any]], *, tenant_id: str, owner_prefix: str = "synthetic-user",
    ) -> tuple[list[PatientContextProjection], ImportReport]:
        if not 50 <= len(records) <= 200:
            raise ValueError("Meddies demo import must contain between 50 and 200 records")
        canonical = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        output: list[PatientContextProjection] = []
        seen: set[str] = set()
        duplicates = 0
        missing = 0
        for index, raw in enumerate(records):
            demographics = raw.get("demographics")
            history = raw.get("medical_history")
            if not isinstance(demographics, dict) or not isinstance(history, dict):
                missing += 1
                continue
            record_key = str(demographics.get("patient_id") or raw.get("persona_id") or hashlib.sha256(
                json.dumps(raw, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()[:20])
            if record_key in seen:
                duplicates += 1
                continue
            seen.add(record_key)
            conditions = _string_list(history.get("conditions") or history.get("chronic_conditions"))
            medications = _named_items(raw.get("medications"), "current_medications", "drug_name")
            allergies = _named_items(history, "allergies", "allergen")
            safe_demographics = {
                key: demographics.get(key)
                for key in ("age", "gender", "province", "residence_type") if key in demographics
            }
            lifestyle = raw.get("lifestyle") if isinstance(raw.get("lifestyle"), dict) else {}
            healthcare = (
                raw.get("healthcare_behavior") if isinstance(raw.get("healthcare_behavior"), dict) else {}
            )
            safe_social = {
                key: lifestyle.get(key)
                for key in ("smoking_status", "alcohol_consumption", "exercise_frequency") if key in lifestyle
            }
            safe_social.update({
                key: healthcare.get(key)
                for key in ("healthcare_seeking_pattern", "health_literacy_level") if key in healthcare
            })
            metadata = raw.get("generation_metadata") if isinstance(raw.get("generation_metadata"), dict) else {}
            output.append(PatientContextProjection(
                patient_id=f"meddies-{record_key}", tenant_id=tenant_id,
                owner_subject=f"{owner_prefix}-{index}", demographics=safe_demographics,
                medical_history=conditions, medications=medications, allergies=allergies,
                social_context=safe_social, encounter_summaries=[],
                missing_fields=[name for name, value in {
                    "medical_history": conditions, "medications": medications, "allergies": allergies,
                }.items() if not value],
                provenance=PatientProvenance(
                    source=MEDDIES_SOURCE, source_revision=MEDDIES_REVISION,
                    license=MEDDIES_LICENSE, synthetic=True,
                    dataset_version=str(metadata.get("schema_version") or "unknown"),
                ),
            ))
        return output, ImportReport(
            imported=len(output), duplicates=duplicates, missing_required=missing,
            content_sha256=hashlib.sha256(canonical.encode()).hexdigest(),
        )


def _string_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item)[:200] for item in value if isinstance(item, (str, int, float))][:20]
    if isinstance(value, str) and value.strip():
        return [value[:200]]
    return []


def _named_items(container: object, collection: str, field: str) -> list[str]:
    if not isinstance(container, dict):
        return []
    items = container.get(collection)
    if not isinstance(items, list):
        return []
    return [str(item[field])[:200] for item in items if isinstance(item, dict) and item.get(field)][:20]
