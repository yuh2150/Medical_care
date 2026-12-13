"""DEV-only, non-destructive RAG readiness gate; never connects to staging."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from medical_ai.rag.evaluation.clinical_review import assess_reviews
from medical_ai.rag.evaluation.local_runtime import build_service
from medical_ai.rag.evaluation.quality import evaluate_dataset, load_dataset
from scripts.evaluate_rag_quality import FIXTURE

ROOT = Path(__file__).resolve().parents[1]
DATASET = FIXTURE.with_name("p1_9_quality_v2.json")
CHANGED_PYTHON = (
    "src/medical_ai/rag/application/clinical_safety.py",
    "src/medical_ai/rag/evaluation/quality.py",
    "src/medical_ai/rag/evaluation/clinical_review.py",
    "scripts/evaluate_rag_quality_v2.py",
    "scripts/prepare_rag_clinical_review.py",
    "scripts/check_rag_readiness.py",
    "tests/rag/test_p1_9_readiness.py",
)
_DROP_ENV = (
    "P05_POSTGRES_URL", "P05_DATABASE_VERIFIED", "TEST_POSTGRES_URL", "DATABASE_URL",
    "APP_DATABASE_URL", "FASTAPI_DATABASE_URL", "RAG_DATABASE_URL", "POSTGRES_URL",
    "QDRANT_URL", "OPENSEARCH_URL", "S3_ENDPOINT_URL", "MINIO_ENDPOINT",
    "RAG_LLM_API_KEY", "OPENAI_API_KEY", "LITELLM_API_KEY", "RAG_LLM_BASE_URL",
    "OPENAI_BASE_URL", "LITELLM_BASE_URL",
)
_PRIVACY_FIELDS = (
    "provider_identity", "approved_endpoint_and_model", "retention_policy_evidence",
    "training_usage_evidence", "data_residency_evidence", "phi_handling_evidence",
    "contractual_safeguards_evidence", "logging_and_subprocessor_evidence",
    "security_privacy_reviewer", "review_date",
)


def sanitized_dev_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in _DROP_ENV:
        env.pop(key, None)
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(ROOT)))
    env["APP_ENV"] = env["ENVIRONMENT"] = "dev"
    env["DATABASE_INIT_ON_STARTUP"] = "false"
    return env


def migration_files_gate() -> dict:
    versions = ROOT / "src" / "medical_ai" / "platform" / "persistence" / "versions"
    expected = ("0004_job_delivery.sql", "0005_rag_ingest_state.sql", "0006_rag_lifecycle.sql")
    missing = [name for name in expected if not (versions / name).is_file()]
    return {"status": "FAIL" if missing else "PASS", "checked": list(expected), "missing": missing,
            "meaning": "file inventory only; no database migration was executed"}


def privacy_gate(path: Path | None) -> dict:
    if path is None:
        return {"status": "BLOCKED", "submitted_items": 0, "required_items": len(_PRIVACY_FIELDS),
                "reason": "provider identity, policy and contractual evidence have not been independently verified"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        submitted = sum(isinstance(data.get(key), str) and bool(data[key].strip()) for key in _PRIVACY_FIELDS)
    except (OSError, ValueError, AttributeError):
        return {"status": "FAIL", "submitted_items": 0, "required_items": len(_PRIVACY_FIELDS),
                "reason": "invalid privacy evidence manifest"}
    return {"status": "BLOCKED", "submitted_items": submitted, "required_items": len(_PRIVACY_FIELDS),
            "reason": "submitted references still require independent security/privacy review"}


def run_dev_command(command: list[str]) -> tuple[int, str]:
    result = subprocess.run(command, cwd=ROOT, env=sanitized_dev_env(),
                            capture_output=True, text=True, check=False, timeout=300)
    return result.returncode, result.stdout + result.stderr


def run_checks(*, run_dev: bool, first_review: Path | None = None,
               second_review: Path | None = None, adjudicated_review: Path | None = None,
               privacy_evidence: Path | None = None) -> dict:
    dataset, digest = load_dataset(DATASET)
    evaluation = evaluate_dataset(dataset, digest, build_service)
    eval_gate = {"status": "PASS" if not evaluation["synthetic_failures"] else "FAIL",
                 "dataset_version": dataset["version"], "sha256": digest,
                 "cases": evaluation["sample_size"], "synthetic_mismatches": evaluation["synthetic_failures"],
                 "clinician_reviewed_cases": 0}
    if run_dev:
        try:
            exit_code, output = run_dev_command([sys.executable, "-m", "pytest", "-q", "-rs"])
            passed = int(re.search(r"(\d+) passed", output).group(1)) if re.search(r"(\d+) passed", output) else 0
            skipped = int(re.search(r"(\d+) skipped", output).group(1)) if re.search(r"(\d+) skipped", output) else 0
            failed = int(re.search(r"(\d+) failed", output).group(1)) if re.search(r"(\d+) failed", output) else 0
            pytest_gate = {"status": "PASS" if exit_code == 0 and passed > 0 else "FAIL",
                           "passed": passed, "skipped": skipped, "failed": failed, "exit_code": exit_code}
        except (OSError, subprocess.TimeoutExpired):
            pytest_gate = {"status": "FAIL", "reason": "DEV pytest could not complete"}
        ruff = ROOT / ".venv" / "Scripts" / "ruff.exe"
        try:
            exit_code, _ = run_dev_command([str(ruff), "check", *CHANGED_PYTHON])
            ruff_gate = {"status": "PASS" if exit_code == 0 else "FAIL", "exit_code": exit_code,
                         "files_checked": len(CHANGED_PYTHON)}
        except (OSError, subprocess.TimeoutExpired):
            ruff_gate = {"status": "FAIL", "reason": "Scoped Ruff could not complete"}
    else:
        pytest_gate = {"status": "SKIP", "reason": "run with --run-dev"}
        ruff_gate = {"status": "SKIP", "reason": "run with --run-dev"}
    review_ids = {f"C{index:02d}" for index in range(1, len(dataset["cases"]) + 1)}
    review_outcomes = [{**item, "id": f"C{index:02d}"} for index, item in enumerate(evaluation["outcomes"], start=1)]
    try:
        clinical_gate = assess_reviews(digest=digest, case_ids=review_ids, outcomes=review_outcomes,
                                       first_path=first_review, second_path=second_review,
                                       adjudicated_path=adjudicated_review)
    except (OSError, ValueError, KeyError, TypeError):
        clinical_gate = {"status": "FAIL", "reason": "invalid or inconsistent independent review records",
                         "clinical_metrics": None}
    gates = {"pytest_dev": pytest_gate, "ruff_changed": ruff_gate, "evaluation_synthetic": eval_gate,
             "migration_files": migration_files_gate(),
             "staging_postgres_and_four_services": {"status": "BLOCKED",
                 "reason": "requires verified isolated endpoints, explicit approval and recorded live results"},
             "clinical_review": clinical_gate, "llm_privacy": privacy_gate(privacy_evidence)}
    dev_ready = all(gates[key]["status"] == "PASS" for key in
                    ("pytest_dev", "ruff_changed", "evaluation_synthetic", "migration_files"))
    return {"decision": "DEV READINESS COMPLETE" if dev_ready else "DEV READINESS INCOMPLETE",
            "production_decision": "NO-GO", "gates": gates}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dev", action="store_true", help="Run isolated DEV pytest and scoped Ruff")
    parser.add_argument("--first-review", type=Path)
    parser.add_argument("--second-review", type=Path)
    parser.add_argument("--adjudicated-review", type=Path)
    parser.add_argument("--privacy-evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_checks(run_dev=args.run_dev, first_review=args.first_review,
                                second_review=args.second_review, adjudicated_review=args.adjudicated_review,
                                privacy_evidence=args.privacy_evidence), sort_keys=True))


if __name__ == "__main__":
    main()
