from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medical_ai.claims.evaluation import evaluate_predictions


def main() -> None:
    path = ROOT / "benchmarks" / "ai04_claim_verification_v1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    report = {
        method: evaluate_predictions(payload["cases"], method=method)
        for method in ("citation_only", "semantic", "rag_claim")
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
