"""Run the previously deferred ten tests against THIS disposable Compose database."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

from scripts.project_status import record_task


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/evidence/integration" / uuid4().hex
    output.mkdir(parents=True, exist_ok=True)
    criteria = [
        "All ten existing integration tests executed",
        "No failure, error or skip",
        "Isolated PostgreSQL and real Helm",
    ]
    record_task("existing_integration_tests", "IN_PROGRESS", acceptance=criteria)
    env = os.environ.copy()
    env.update(
        P05_POSTGRES_URL="postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test",
        P05_DATABASE_VERIFIED="test",
        TEST_POSTGRES_URL="postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test",
        OTEL_TRACING_ENABLED="false",
        PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))),
        PYTHONIOENCODING="utf-8",
    )
    env["PATH"] = str(root / ".tools/helm/windows-amd64") + os.pathsep + env["PATH"]
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-m",
        "integration",
        "--junitxml",
        str(output / "junit.xml"),
        "--basetemp",
        str(output / ("tmp-" + uuid4().hex)),
    ]
    run = subprocess.run(
        command, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
    )
    (output / "pytest.log").write_text(run.stdout + run.stderr, encoding="utf-8")
    suite = ET.parse(output / "junit.xml").getroot()
    counts = {
        name: sum(int(s.attrib.get(name, 0)) for s in suite.iter("testsuite"))
        for name in ("tests", "failures", "errors", "skipped")
    }
    passed = (
        run.returncode == 0 and counts["tests"] == 10 and all(counts[k] == 0 for k in ("failures", "errors", "skipped"))
    )
    evidence = {
        "counts": counts,
        "exit_code": run.returncode,
        "acceptance": "PASS" if passed else "FAIL",
        "database_target": "127.0.0.1:55434/medicalcare_test",
        "compose": "infrastructure/compose/ai.integration.yaml",
    }
    (output / "result.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    record_task(
        "existing_integration_tests",
        "COMPLETED" if passed else "FAILED",
        acceptance=criteria,
        evidence=[str((output / name).relative_to(root)) for name in ("junit.xml", "pytest.log", "result.json")],
        details=evidence,
    )
    print(run.stdout[-10000:] + run.stderr[-2000:])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
