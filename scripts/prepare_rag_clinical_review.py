"""Print a blinded PHI-free review packet; no labels or files are created."""

from __future__ import annotations

import json

from medical_ai.rag.evaluation.clinical_review import prepare_review_packet
from medical_ai.rag.evaluation.quality import load_dataset
from scripts.evaluate_rag_quality import FIXTURE
from tests.rag.test_canonical_runtime import build_service


def run() -> dict:
    dataset, digest = load_dataset(FIXTURE.with_name("p1_9_quality_v2.json"))
    return prepare_review_packet(dataset, digest, build_service)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
