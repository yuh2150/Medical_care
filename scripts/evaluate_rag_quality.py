"""Run the versioned PHI-free quality fixture against local DEV adapters."""

from __future__ import annotations

import json
from pathlib import Path

from medical_ai.rag.evaluation.local_runtime import build_service
from medical_ai.rag.evaluation.quality import evaluate_dataset, load_dataset

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "rag" / "fixtures" / "p1_8_quality_v1.json"


def run(*, version: int = 1, review: bool = False) -> dict:
    fixtures = {1: FIXTURE, 2: FIXTURE.with_name("p1_9_quality_v2.json")}
    dataset, digest = load_dataset(fixtures[version])
    if review:
        from medical_ai.rag.evaluation.clinical_review import prepare_review_packet

        return prepare_review_packet(dataset, digest, build_service)
    return evaluate_dataset(dataset, digest, build_service)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
