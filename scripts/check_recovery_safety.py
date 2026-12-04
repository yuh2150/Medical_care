"""Strict recovery safety gate: known expected failures also block acceptance."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests" / "safety"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    accepted = result.testsRun > 0 and result.wasSuccessful() and not result.expectedFailures and not result.skipped
    print(json.dumps({
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "known_gaps": [test.id() for test, _ in result.expectedFailures],
        "skipped": len(result.skipped),
        "acceptance": "PASS" if accepted else "BLOCKED",
        "scope": "synthetic engineering regression; not clinical validation",
    }, indent=2))
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
