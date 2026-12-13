from __future__ import annotations

import ast
import importlib
import os
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_canonical_source_does_not_depend_on_legacy_packages():
    legacy = {"src", "airflow_tasks", "constants", "core", "entity", "logs", "services", "serving", "utils"}
    violations = []
    for path in (ROOT / "src/medical_ai").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            violations.extend((str(path.relative_to(ROOT)), name) for name in modules
                              if name.split(".")[0] in legacy)
    assert violations == []


def test_legacy_aliases_preserve_module_and_exception_identity():
    for old, new in [
        ("src.core.errors", "medical_ai.core.errors"),
        ("src.entity.artifact_entity", "medical_ai.ml.domain.artifacts"),
        ("src.utils.artifact_store", "medical_ai.platform.storage.s3_artifacts"),
        ("src.airflow_tasks.tasks", "medical_ai.orchestration.airflow.tasks"),
    ]:
        assert importlib.import_module(old) is importlib.import_module(new)


def test_historical_artifact_pickle_class_still_resolves():
    from medical_ai.ml.domain.artifacts import DataIngestionArtifact

    assert pickle.loads(b"csrc.entity.artifact_entity\nDataIngestionArtifact\n.") is DataIngestionArtifact


def test_cli_help_does_not_load_training_or_start_services():
    code = (
        "import runpy,sys; sys.argv=['medical_ai','--help']; "
        "\ntry: runpy.run_module('medical_ai',run_name='__main__')"
        "\nexcept SystemExit as exc: assert exc.code == 0"
        "\nassert not {'torch','mlflow','celery','uvicorn'} & sys.modules.keys()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT, capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + str(ROOT)},
    )
    assert result.returncode == 0, result.stderr
    assert "api" in result.stdout and "worker" in result.stdout


def test_offline_rag_runtime_does_not_import_test_modules():
    path = ROOT / "src/medical_ai/rag/evaluation/local_runtime.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("tests")
                   for node in ast.walk(tree))


def test_historical_training_commands_delegate_without_running_training():
    from medical_ai.ml.pipelines import full_training, runner

    assert importlib.import_module("main").main is runner.main
    assert importlib.import_module("pipeline_mlflow_tracking").main is full_training.main
