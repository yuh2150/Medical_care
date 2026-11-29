"""Run the versioned PHI-free quality fixture against local DEV adapters."""

from __future__ import annotations

import json
from pathlib import Path

from medical_ai.rag.evaluation.quality import evaluate_dataset, load_dataset
from tests.rag.test_canonical_runtime import build_service

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "rag" / "fixtures" / "p1_8_quality_v1.json"


def run() -> dict:
    dataset, digest = load_dataset(FIXTURE)
    return evaluate_dataset(dataset, digest, build_service)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
