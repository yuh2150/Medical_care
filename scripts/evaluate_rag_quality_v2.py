"""Run the additive, versioned P1.9 PHI-free quality fixture on DEV adapters."""

from __future__ import annotations

import json

from scripts.evaluate_rag_quality import run as evaluate_quality


def run() -> dict:
    return evaluate_quality(version=2)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
