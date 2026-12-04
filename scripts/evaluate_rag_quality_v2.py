"""Run the additive, versioned P1.9 PHI-free quality fixture on DEV adapters."""

from __future__ import annotations

import json

from medical_ai.rag.evaluation.quality import evaluate_dataset, load_dataset
from scripts.evaluate_rag_quality import FIXTURE
from tests.rag.test_canonical_runtime import build_service


def run() -> dict:
    dataset, digest = load_dataset(FIXTURE.with_name("p1_9_quality_v2.json"))
    return evaluate_dataset(dataset, digest, build_service)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
