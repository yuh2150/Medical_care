"""Actual DVC no-op/cache-restore/forced-rebuild verification on licensed TRAIN/DEV in an isolated no-SCM workspace."""

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import yaml

from scripts.knowledge_graph_status import update_graph_checkpoint
from scripts.project_status import record_task

ROOT = Path(__file__).resolve().parents[1]


def hashes(path):
    return {p.relative_to(path).as_posix(): sha256(p.read_bytes()).hexdigest() for p in path.rglob("*") if p.is_file()}


def main():
    root = ROOT / "artifacts/evidence/dvc_reproduction" / uuid4().hex
    workspace = root / "workspace"
    (workspace / "input/prior_encoder").mkdir(parents=True)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
        "PYTHONIOENCODING": "utf-8",
        "DVC_NO_ANALYTICS": "true",
        "DVC_CHECK_UPDATE": "false",
    }
    dvc = [str(ROOT / ".venv-dvc/Scripts/python.exe"), "-m", "dvc"]
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    prior = ROOT / Path(state["knowledge_graph"]["relation_encoder_development"]).parent
    sources = [
        (ROOT / "artifacts/benchmarks/fresh/biored" / n, workspace / "input" / n)
        for n in ("relation-training.json", "relation-development.json", "README.txt")
    ]
    sources += [
        (prior / n, workspace / "input/prior_encoder" / n) for n in ("result.json", "development-predictions.json")
    ]
    for source, target in sources:
        shutil.copyfile(source, target)
    commands = []

    def run(name, args):
        result = subprocess.run(
            [*dvc, *args],
            cwd=workspace,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )
        (root / (name + ".log")).write_text(result.stdout + result.stderr, encoding="utf-8")
        commands.append(
            {
                "name": name,
                "argv": args,
                "returncode": result.returncode,
                "evidence": str((root / (name + ".log")).relative_to(ROOT)),
            }
        )
        if result.returncode:
            raise RuntimeError("Actual DVC command failed: " + name + "; see saved log")
        return result.stdout + result.stderr

    run("version", ["--version"])
    run("init", ["init", "--no-scm"])
    run("cache_type", ["config", "cache.type", "copy"])
    # DVC run-cache hashes + temporary filenames exceed Windows path limits below
    # a deeply nested experiment directory. Keep the cache in a bounded short workspace path.
    cache = ROOT / ".cache/dvc-repro" / root.name[:12]
    run("cache_directory", ["config", "cache.dir", str(cache)])
    script = ROOT / "scripts/run_relation_development_v3.py"
    command = subprocess.list2cmdline(
        [
            sys.executable,
            str(script),
            "--input-dir",
            "input",
            "--prior-encoder-dir",
            "input/prior_encoder",
            "--output-dir",
            "results",
            "--lexical-only",
            "--no-checkpoint",
        ]
    )
    pipeline = {
        "stages": {
            "relation_development": {
                "cmd": command,
                "deps": [
                    "input",
                    str(script),
                    str(ROOT / "src/medical_ai/knowledge_graph/application/relation_development.py"),
                    str(ROOT / "src/medical_ai/knowledge_graph/application/association_model.py"),
                    str(ROOT / "artifacts/benchmarks/fresh/biored/frozen-manifest.json"),
                ],
                "outs": ["results"],
            }
        }
    }
    (workspace / "dvc.yaml").write_text(yaml.safe_dump(pipeline, sort_keys=False), encoding="utf-8")
    run("first_repro", ["repro"])
    first = hashes(workspace / "results")
    lock = (workspace / "dvc.lock").read_bytes()
    no_op = run("no_op_repro", ["repro"])
    assert first == hashes(workspace / "results") and lock == (workspace / "dvc.lock").read_bytes()
    # Remove one exact known output inside this run only, then prove actual DVC cache recovery.
    missing = (workspace / "results/result.json").resolve()
    if not missing.is_relative_to(workspace.resolve()):
        raise ValueError("Restore target escaped isolated workspace")
    missing.unlink()
    run("cache_checkout", ["checkout"])
    assert first == hashes(workspace / "results")
    run("forced_repro", ["repro", "--force"])
    assert first == hashes(workspace / "results")
    status = run("status", ["status", "--json"])
    assert json.loads(status) == {}
    report = {
        "tooling_lock": "configs/repro/requirements.lock",
        "tooling_lock_sha256": sha256((ROOT / "configs/repro/requirements.lock").read_bytes()).hexdigest(),
        "ai_environment": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "dvc_version": (root / "version.log").read_text().strip(),
        "workspace": str(workspace.relative_to(ROOT)),
        "cache_directory": str(cache.relative_to(ROOT)),
        "commands": commands,
        "source_inputs": {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p, _ in sources},
        "output_hashes": first,
        "no_op_lock_unchanged": True,
        "cache_restore_verified": True,
        "forced_rebuild_byte_identical": True,
        "clean_status": True,
        "no_op_output": no_op,
        "scope": "Deterministic CPU relation-feature training/development pipeline in isolated no-SCM DVC; not GPU bitwise or root legacy skin pipeline reproduction",
        "holdout_read": False,
        "skin_training_executed": False,
        "provider_calls": 0,
        "clinical_approvals": 0,
        "root_legacy_pipeline_limits": [
            "Root dvc.yaml contains Bash-style PYTHONPATH commands",
            "Root skin training remains suspended",
            "No remote DVC data store configured/verified",
        ],
    }
    path = root / "result.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    record_task(
        "dvc_ai_reproduction",
        "COMPLETED",
        acceptance=[
            "Pinned isolated DVC CLI executes a real AI train/dev stage",
            "No-op,cache restoration and forced byte-identical rebuild verified",
            "No root skintraining,holdout tuning,medical approval or provider bypass",
        ],
        evidence=[
            str(path.relative_to(ROOT)),
            str((workspace / "dvc.yaml").relative_to(ROOT)),
            str((workspace / "dvc.lock").relative_to(ROOT)),
            *[c["evidence"] for c in commands],
        ],
        details=report,
    )
    update_graph_checkpoint(dvc_reproduction=str(path.relative_to(ROOT)))
    print(json.dumps({"result": str(path), "verified": True, "outputs": len(first)}), flush=True)


if __name__ == "__main__":
    main()
