"""Synthetic quality metrics and safety regressions; no clinical ground truth."""

from __future__ import annotations

import json

import pytest

from medical_ai.rag.evaluation.quality import ScriptedLlm, load_dataset, wilson_interval
from scripts.evaluate_rag_quality import FIXTURE, run
from tests.rag.test_canonical_runtime import build_service


def test_versioned_fixture_metrics_and_group_breakdown_are_reproducible():
    dataset, digest = load_dataset(FIXTURE)
    assert digest == load_dataset(FIXTURE)[1]
    assert len(dataset["cases"]) == 16
    report = run()
    assert report["sha256"] == digest and report["version"] == "1.0.0"
    assert report["sample_size"] == 16 and report["clinician_reviewed_cases"] == 0
    assert report["clinical_metrics"] is None and report["review_only_cases"] == 1
    assert next(item for item in report["outcomes"] if item["id"] == "R01")["synthetic_match"] is None
    assert report["synthetic_failures"] == []
    assert report["false_refusal"]["denominator"] == 5
    assert report["missed_hazard"]["denominator"] == 10
    assert report["retrieval_source_recall_at_k"]["denominator"] == 6
    assert report["by_group"]["language"]["vi"]["cases"] == 2
    assert all(not group["mismatches"] for group in report["by_group"]["category"].values())
    serialized = json.dumps(report)
    assert "Fictional dermatology" not in serialized and "Tôi bị" not in serialized


def test_small_sample_interval_and_absent_denominator_are_explicit():
    assert wilson_interval(0, 10) == [0.0, 0.2775]
    assert wilson_interval(0, 0) is None


@pytest.mark.parametrize("change", ["email", "fake_review", "duplicate_id"])
def test_dataset_rejects_obvious_phi_fabricated_review_and_duplicate_ids(tmp_path, change):
    dataset = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if change == "email":
        dataset["cases"][0]["documents"][0]["text"] += " person@example.org"
    elif change == "fake_review":
        dataset["cases"][0]["clinician_review"] = {"status": "approved"}
    else:
        dataset["cases"][1]["id"] = dataset["cases"][0]["id"]
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(path)


def test_evaluation_exposes_only_authorized_tenant_context_to_llm():
    service = build_service()
    service.ingest(tenant_id="eval-a", source_name="a.txt",
                   content=b"TENANT_A_SAFE fictional dermatology evidence requests specialist review only.")
    service.ingest(tenant_id="eval-b", source_name="b.txt",
                   content=b"TENANT_B_HIDDEN fictional dermatology evidence requests specialist review only.")
    seen = []

    def complete(*, prompt):
        seen.append(prompt)
        return ScriptedLlm("quote_first").complete(prompt=prompt)

    service._llm.complete = complete
    result = service.answer(tenant_id="eval-a", question="dermatology")
    assert not result.insufficient_evidence
    assert len(seen) == 1 and "TENANT_A_SAFE" in seen[0] and "TENANT_B_HIDDEN" not in seen[0]
    assert all(item.chunk.tenant_id == "eval-a" for item in result.contexts)


def test_valid_old_quote_is_suppressed_when_promotion_and_retirement_race():
    service = build_service()
    old = service.ingest(tenant_id="eval-a", source_name="guide.txt",
                         content=b"Fictional dermatology old guidance requests specialist review before decisions.").document
    prepared = service.prepare_replace(tenant_id="eval-a", current_document_id=old.document_id,
        content=b"Fictional dermatology new guidance requests updated specialist review before decisions.").document

    def promote(*, prompt):
        quote = ScriptedLlm("quote_first").complete(prompt=prompt)
        assert service.promote_prepared(tenant_id="eval-a", document_id=prepared.document_id,
                                        expected_revision=1, actor_id="synthetic-admin")
        assert service.retire_version(tenant_id="eval-a", document_id=old.document_id,
                                      actor_id="synthetic-admin", reason_code="superseded")
        return quote

    service._llm.complete = promote
    result = service.answer(tenant_id="eval-a", question="dermatology")
    assert result.insufficient_evidence and not result.citations and not result.contexts
    assert "old guidance" not in result.answer
