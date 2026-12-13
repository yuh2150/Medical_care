"""Print a blinded PHI-free review packet; no labels or files are created."""

from __future__ import annotations

import json

from scripts.evaluate_rag_quality import run as evaluate_quality


def run() -> dict:
    return evaluate_quality(version=2, review=True)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
