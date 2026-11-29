from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medical_ai.agents.evaluation.patient_booking_benchmark import evaluate_patient_booking_benchmark


def main() -> None:
    payload = json.loads((ROOT / "benchmarks" / "ai08_patient_booking_v1.json").read_text(encoding="utf-8"))
    print(json.dumps(evaluate_patient_booking_benchmark(payload["cases"]), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
