from __future__ import annotations

import pytest

from medical_ai.patients.meddies import (
    MEDDIES_LICENSE,
    MEDDIES_REVISION,
    MeddiesSyntheticImporter,
)


def _records(count: int) -> list[dict]:
    return [{
        "demographics": {
            "patient_id": f"persona-{index}", "age": 20 + index % 60,
            "gender": "synthetic", "province": "demo",
        },
        "medical_history": {
            "chronic_conditions": [f"synthetic-condition-{index % 3}"],
            "allergies": [{"allergen": "synthetic-allergen"}],
        },
        "medications": {"current_medications": [{"drug_name": "synthetic-medication"}]},
        "lifestyle": {"smoking_status": "synthetic"},
        "healthcare_behavior": {"health_literacy_level": "synthetic"},
        "generation_metadata": {"schema_version": "1.1.0"},
        "llm_fields": {"free_text": "ignored by the allowlist"},
    } for index in range(count)]


def test_bounded_meddies_import_preserves_provenance_and_allowlists_fields():
    projections, report = MeddiesSyntheticImporter().import_records(_records(50), tenant_id="demo")
    assert report.imported == 50
    assert report.duplicates == 0
    assert len(report.content_sha256) == 64
    assert projections[0].provenance.license == MEDDIES_LICENSE
    assert projections[0].provenance.source_revision == MEDDIES_REVISION
    assert projections[0].provenance.synthetic is True
    assert projections[0].provenance.dataset_version == "1.1.0"
    assert projections[0].medications == ["synthetic-medication"]
    assert projections[0].allergies == ["synthetic-allergen"]
    assert "free_text" not in projections[0].model_dump_json()


@pytest.mark.parametrize("count", [49, 201])
def test_meddies_import_rejects_unbounded_batches(count: int):
    with pytest.raises(ValueError, match="between 50 and 200"):
        MeddiesSyntheticImporter().import_records(_records(count), tenant_id="demo")


def test_meddies_import_reports_duplicate_and_missing_schema():
    records = _records(50)
    records[1]["demographics"]["patient_id"] = records[0]["demographics"]["patient_id"]
    records[2].pop("medical_history")
    projections, report = MeddiesSyntheticImporter().import_records(records, tenant_id="demo")
    assert len(projections) == 48
    assert report.duplicates == 1
    assert report.missing_required == 1
