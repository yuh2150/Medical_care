"""Non-destructive CLI/help/service checks for the handbook; never trains skin, approves data or calls a provider."""

import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import requests

from scripts.project_status import record_task


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "artifacts/evidence/handbook_commands" / uuid4().hex
    output.mkdir(parents=True)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
        "PYTHONIOENCODING": "utf-8",
        "OTEL_TRACING_ENABLED": "false",
        "HF_HUB_OFFLINE": "1",
    }
    commands = {
        "base_python": [sys.executable, "--version"],
        "uvicorn": [sys.executable, "-m", "uvicorn", "--version"],
        "graph_builder_help": [sys.executable, "-m", "scripts.build_medical_graph", "--help"],
        "dataset_split_help": [sys.executable, "-m", "scripts.prepare_skin_dataset", "--help"],
        "skin_evaluation_help_only": [sys.executable, "-m", "scripts.evaluate_skin_v2", "--help"],
        "celery_help_not_live_broker": [
            sys.executable,
            "-m",
            "celery",
            "-A",
            "medical_ai.workers.worker:celery_app",
            "--help",
        ],
        "mlflow_cli": [sys.executable, "-m", "mlflow", "--version"],
        "dvc_cli": [
            str(root / ".venv-dvc/Scripts/python.exe")
            if (root / ".venv-dvc/Scripts/python.exe").exists()
            else sys.executable,
            "-m",
            "dvc",
            "--version",
        ],
        "compose_services": [
            "docker",
            "compose",
            "-f",
            "infrastructure/compose/ai.integration.yaml",
            "config",
            "--services",
        ],
        "graph_compose_services": [
            "docker",
            "compose",
            "-f",
            "infrastructure/compose/knowledge-graph.integration.yaml",
            "config",
            "--services",
        ],
        "postgres_ready": [
            "docker",
            "compose",
            "-f",
            "infrastructure/compose/ai.integration.yaml",
            "exec",
            "-T",
            "postgres",
            "pg_isready",
            "-U",
            "medicalcare_test",
            "-d",
            "medicalcare_test",
        ],
    }
    if (root / ".venv-training/Scripts/python.exe").exists():
        commands["gpu_environment_version"] = [
            str(root / ".venv-training/Scripts/python.exe"),
            "-c",
            'import json,sys,torch; print(json.dumps({"python":sys.version.split()[0],"torch":torch.__version__,"cuda_build":torch.version.cuda,"cuda_available":torch.cuda.is_available()}))',
        ]
    if shutil.which("uv"):
        commands["uv_cli"] = ["uv", "--version"]
    rows = []
    for name, command in commands.items():
        try:
            run = subprocess.run(
                command,
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
            (output / (name + ".log")).write_text(run.stdout + run.stderr, encoding="utf-8")
            rows.append(
                {
                    "name": name,
                    "command": command,
                    "returncode": run.returncode,
                    "status": "VERIFIED" if run.returncode == 0 else "BLOCKED_OR_FAILED",
                    "evidence": str((output / (name + ".log")).relative_to(root)),
                    "scope": "CLI/help/schema only; no training/evaluation execution"
                    if "help" in name
                    else "Specified version/service command only",
                }
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            rows.append({"name": name, "command": command, "status": "BLOCKED", "reason": type(exc).__name__})
    health = {}
    for name, url in {
        "minio": "http://127.0.0.1:58000/minio/health/live",
        "qdrant": "http://127.0.0.1:56333/readyz",
        "opensearch": "http://127.0.0.1:58001/_cluster/health",
        "neo4j": "http://127.0.0.1:57474/",
    }.items():
        try:
            response = requests.get(url, timeout=5)
            health[name] = {"http_status": response.status_code, "status": "VERIFIED" if response.ok else "BLOCKED"}
        except requests.RequestException as exc:
            health[name] = {"status": "BLOCKED", "reason": type(exc).__name__}
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "commands": rows,
        "service_health": health,
        "provider_calls": 0,
        "medical_approvals": 0,
        "dermatology_training_executed": False,
        "scope": "Selected real non-destructive checks; does not claim every60runbook flow or clinical positive acceptance",
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    record_task(
        "handbook_command_verification",
        "COMPLETED",
        acceptance=[
            "Actual selected CLI/help/health checks retained",
            "Unavailable dependencies explicitly reported",
            "No corpus approval/provider generation/skintraining",
        ],
        evidence=[str(path.relative_to(root)), *[r["evidence"] for r in rows if "evidence" in r]],
        details=result,
    )
    print(
        json.dumps(
            {
                "evidence": str(path.relative_to(root)),
                "commands": [{k: r[k] for k in ("name", "status")} for r in rows],
                "health": health,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
