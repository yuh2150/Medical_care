"""Save actual full-regression, safety and scoped-lint evidence on isolated services."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

from scripts.project_status import record_task

CHANGED = [
    "scripts/sync_technical_checkpoint.py",
    "scripts/verify_graph_outcomes.py",
    "scripts/run_relation_development_v3.py",
    "scripts/train_contextual_relation_classifier.py",
    "scripts/reproduce_relation_pipeline.py",
    "scripts/verify_graph_concurrency.py",
    "scripts/verify_handbook_commands.py",
    "scripts/build_agent_chat_functional_audit.py",
    "scripts/verify_knowledge_http.py",
    "src/medical_ai/api/schemas/rag.py",
    "tests/agents/test_ai01_rag_agent_e2e.py",
    "scripts/knowledge_runtime.py",
    "scripts/live_http_fault.py",
    "scripts/run_knowledge_experiment.py",
    "scripts/synchronize_medical_knowledge.py",
    "scripts/run_retrieval_development.py",
    "scripts/verify_live_rag.py",
    "scripts/verify_skin_api_v2.py",
    "scripts/render_graduation_appendices.py",
    "scripts/document_dataset_profiles.py",
    "scripts/assess_ai_completion.py",
    "scripts/validate_graduation_handbook.py",
    "scripts/train_relation_encoder.py",
    "scripts/build_graduation_inventory.py",
    "scripts/summarize_medical_uncertainty.py",
    "scripts/finalize_medical_development_v2.py",
    "scripts/analyze_graph_failures.py",
    "scripts/benchmark_adaptive_graph_v2.py",
    "scripts/analyze_medical_development.py",
    "scripts/prepare_medical_benchmarks_v2.py",
    "scripts/train_biomedical_ner.py",
    "scripts/build_semantic_terminology.py",
    "scripts/develop_semantic_linker.py",
    "scripts/develop_association_extractor.py",
    "scripts/evaluate_medical_holdout_v2.py",
    "src/medical_ai/rag/application/adaptive_graph.py",
    "scripts/synchronize_medical_knowledge.py",
    "scripts/evaluate_graph_contracts.py",
    "scripts/import_medical_terminology.py",
    "scripts/evaluate_disease_linking.py",
    "scripts/graph_runtime.py",
    "src/medical_ai/rag/evaluation/graph_metrics.py",
    "scripts/finalize_graph_execution.py",
    "scripts/prepare_graph_review.py",
    "src/medical_ai/platform/persistence/migrations.py",
    "tests/unit/test_migrations.py",
    "tests/integration/test_p05_postgres.py",
    "scripts/verify_graph_agent.py",
    "scripts/knowledge_graph_status.py",
    "scripts/fetch_graph_models.py",
    "scripts/build_medical_graph.py",
    "scripts/benchmark_graph_rag.py",
    "scripts/verify_graph_integration.py",
    "src/medical_ai/api/api/knowledge_graph.py",
    "src/medical_ai/api/app.py",
    "src/medical_ai/agents/graph/state.py",
    "src/medical_ai/agents/tools/knowledge_graph_tool.py",
    "src/medical_ai/rag/application/graph_retrieval.py",
    *[p.as_posix() for p in Path("src/medical_ai/knowledge_graph").rglob("*.py")],
    *[p.as_posix() for p in Path("tests/knowledge_graph").rglob("*.py")],
    "scripts/summarize_retrieval_evidence.py",
    "src/medical_ai/platform/persistence/langgraph_reviews.py",
    "scripts/verify_agentic_runtime.py",
    "scripts/prepare_knowledge_review.py",
    "tests/rag/test_agentic_development.py",
    "src/medical_ai/rag/application/agentic_retrieval.py",
    "src/medical_ai/rag/application/rank_blending.py",
    "src/medical_ai/rag/application/corpus_versions.py",
    "src/medical_ai/rag/evaluation/benchmark.py",
    "src/medical_ai/rag/evaluation/metrics.py",
    "src/medical_ai/rag/application/clinical_safety.py",
    "src/medical_ai/rag/infrastructure/retrieval/cross_encoder.py",
    "scripts/knowledge_runtime.py",
    "scripts/run_retrieval_development.py",
    "src/medical_ai/rag/domain/knowledge.py",
    "src/medical_ai/rag/domain/models.py",
    "src/medical_ai/rag/infrastructure/sources.py",
    "src/medical_ai/rag/infrastructure/parsers/paddle_ocr.py",
    "src/medical_ai/rag/infrastructure/retrieval/qdrant_index.py",
    "src/medical_ai/rag/infrastructure/retrieval/opensearch_index.py",
    "src/medical_ai/rag/application/semantic_chunking.py",
    "src/medical_ai/rag/application/medical_query.py",
    "src/medical_ai/rag/application/ranking_metrics.py",
    "src/medical_ai/rag/application/retrieval.py",
    "src/medical_ai/rag/application/services.py",
    "src/medical_ai/claims/application/extraction.py",
    "src/medical_ai/agents/application/conversation.py",
    "src/medical_ai/agents/tools/calling.py",
    "src/medical_ai/agents/application/run_agent.py",
    "src/medical_ai/agents/tools/rag_tool.py",
    "src/medical_ai/agents/graph/nodes.py",
    "src/medical_ai/agents/domain/models.py",
    "src/medical_ai/bootstrap/container.py",
    "src/medical_ai/core/settings.py",
    "src/medical_ai/api/api/agents.py",
    "src/medical_ai/api/api/rag.py",
    "src/medical_ai/api/schemas/agents.py",
    "src/medical_ai/api/schemas/rag.py",
    "scripts/collect_knowledge.py",
    "scripts/run_knowledge_experiment.py",
    "scripts/verify_knowledge_ocr.py",
    "scripts/verify_knowledge_http.py",
    "tests/rag/test_advanced_knowledge.py",
    "tests/agents/test_advanced_context_tools.py",
    "scripts/project_status.py",
    "scripts/prepare_skin_dataset.py",
    "scripts/train_skin_v2.py",
    "scripts/train_validation_only.py",
    "scripts/evaluate_skin_v2.py",
    "scripts/verify_skin_api_v2.py",
    "scripts/fetch_medical_corpus.py",
    "scripts/fetch_rag_models.py",
    "scripts/fetch_ood_digits.py",
    "scripts/run_integration_evidence.py",
    "scripts/verify_live_rag.py",
    "scripts/live_http_fault.py",
    "scripts/export_core_contract.py",
    "scripts/run_project_validation.py",
    "scripts/finalize_ai_evidence.py",
    "src/medical_ai/ml/reliability/splits.py",
    "src/medical_ai/bookings/core_adapter.py",
    "tests/ml/test_lesion_partitions.py",
    "tests/ml/test_validation_only_training.py",
    "tests/bookings/test_core_adapter.py",
    "tests/rag/test_qdrant_cleanup.py",
]


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/evidence/regression" / uuid4().hex
    output.mkdir(parents=True, exist_ok=True)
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
    criteria = [
        "436 previous tests preserved including 10 real integration tests",
        "10 integration tests execute",
        "New meaningful regressions pass",
        "Zero skips/errors/failures",
    ]
    record_task("full_regression", "IN_PROGRESS", acceptance=criteria)
    commands = {
        "pytest": [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--junitxml",
            str(output / "junit.xml"),
            "--basetemp",
            str(output / "tmp"),
        ],
        "safety": [sys.executable, "scripts/check_recovery_safety.py"],
        "ruff": [str(root / ".venv/Scripts/ruff.exe"), "check", *CHANGED],
    }
    codes = {}
    for name, command in commands.items():
        run = subprocess.run(
            command, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
        (output / f"{name}.log").write_text(run.stdout + run.stderr, encoding="utf-8")
        codes[name] = run.returncode
        print(f"{name}: exit {run.returncode}\n{run.stdout[-5000:]}", flush=True)
    xml = ET.parse(output / "junit.xml").getroot()
    counts = {
        key: sum(int(s.attrib.get(key, 0)) for s in xml.iter("testsuite"))
        for key in ("tests", "failures", "errors", "skipped")
    }
    passed = (
        codes["pytest"] == 0
        and counts["tests"] >= 436
        and all(counts[key] == 0 for key in ("failures", "errors", "skipped"))
    )
    result = {
        "exit_codes": codes,
        "counts": counts,
        "baseline_total": 436,
        "previously_deferred_integration": 10,
        "acceptance": "PASS" if passed and all(code == 0 for code in codes.values()) else "FAIL",
    }
    (output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    record_task(
        "full_regression",
        "COMPLETED" if passed else "FAILED",
        acceptance=criteria,
        evidence=[str((output / f).relative_to(root)) for f in ("junit.xml", "pytest.log", "result.json")],
        details=result,
    )
    record_task(
        "safety_gate",
        "COMPLETED" if codes["safety"] == 0 else "FAILED",
        acceptance=["Strict safety gate 20/20 without expected failure or skip"],
        evidence=[str((output / "safety.log").relative_to(root))],
    )
    record_task(
        "scoped_lint",
        "COMPLETED" if codes["ruff"] == 0 else "FAILED",
        acceptance=["All new Python source/test/runner files pass configured Ruff"],
        evidence=[str((output / "ruff.log").relative_to(root))],
    )
    # Contract tests deliberately use HTTP doubles; never label this a live Core integration.
    core_cases = [case for case in xml.iter("testcase") if "test_core_adapter" in case.attrib.get("classname", "")]
    core_ok = len(core_cases) >= 14 and all(len(case) == 0 for case in core_cases)
    record_task(
        "core_ai_contract_adapter",
        "COMPLETED" if core_ok else "FAILED",
        acceptance=[
            "Typed request/response contract",
            "Explicit confirmation, tenant/revision/token checks",
            "Idempotency identity and safe ambiguous-timeout behavior",
            "Offline HTTP contract tests pass",
        ],
        evidence=["contracts/medical_core_ai_v1.json", str((output / "junit.xml").relative_to(root))],
        details={"test_cases": len(core_cases), "transport": "httpx.MockTransport; not real Core"},
    )
    record_task(
        "core_live_integration",
        "BLOCKED",
        acceptance=[
            "Verified Core endpoint and service token exchange",
            "Minimal projection and durable atomic booking confirmation in real Core",
        ],
        evidence=["contracts/medical_core_ai_v1.json"],
        blockers=["Core service origin, token exchange configuration and implemented capabilities not supplied"],
        details={"registered_as_agent_confirmation_tool": False, "real_appointments_created": 0},
    )
    return 0 if result["acceptance"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
