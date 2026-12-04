"""Read-only recovery inventory. Does not import the application or contact services.

Run: python scripts/audit_ai_recovery.py --output docs/recovery/evidence
Requires PyYAML and Ruff; missing tools are recorded, never treated as a pass.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ("src/agents/", "src/serving/", "src/medical_ai/rag/legacy/")


def command(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=False)


def category(code: str) -> str:
    if code in {"F821", "F822", "F823"}:
        return "undefined_names"
    if code.startswith("S") and not code.startswith("SIM"):
        return "security_review"
    if code == "F401":
        return "unused_imports"
    if code.startswith(("B", "BLE", "TRY")) or code == "RUF012":
        return "correctness_review"
    if code.startswith(("I", "W", "E")):
        return "formatting"
    return "style_modernization"


def source_replacement(path: str) -> str | None:
    mappings = {
        "src/pipelines": "src/medical_ai/ml/pipelines",
        "src/components": "src/medical_ai/ml/components",
        "src/config/configuration.py": "src/medical_ai/ml/config/configuration.py",
        "src/mlflow_utils": "src/medical_ai/ml/mlflow",
        "src/observability": "src/medical_ai/platform/observability",
    }
    for old, new in mappings.items():
        if path == old or path.startswith(old + "/"):
            candidate = new + path[len(old):]
            if (ROOT / candidate).exists():
                return candidate
    return None


def inventory() -> dict:
    parsed, errors, imports = 0, [], []
    for file in sorted((ROOT / "src").rglob("*.py")):
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"))
            parsed += 1
        except (SyntaxError, UnicodeError) as exc:
            errors.append({"path": str(file.relative_to(ROOT)), "error": str(exc)})
            continue
        for node in ast.walk(tree):
            modules = ([a.name for a in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in modules:
                if module.startswith(("src.agents", "agents.", "src.serving", "serving.", "medical_ai.rag.legacy")):
                    imports.append({"path": str(file.relative_to(ROOT)), "line": node.lineno, "module": module})

    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"]
    outputs = []
    for stage, spec in stages.items():
        for key in ("outs", "metrics", "plots"):
            for value in spec.get(key, []):
                outputs.append((stage, next(iter(value)) if isinstance(value, dict) else value))
    deps = []
    for stage, spec in stages.items():
        for dep in spec.get("deps", []):
            if (ROOT / dep).exists():
                continue
            producers = sorted({name for name, path in outputs
                                if name != stage and (dep == path or dep.startswith(path + "/"))})
            replacement = source_replacement(dep)
            kind = ("obsolete_source_path" if replacement else "missing_source_unresolved"
                    if dep.startswith("src/") else "upstream_generated_artifact"
                    if producers else "external_input_unverified")
            deps.append({"stage": stage, "path": dep, "classification": kind,
                         "candidate_replacement": replacement, "producer_stages": producers})

    audit_files = []
    for folder in ("docs/audit", "docs/ai_ml_audit", "docs/plans"):
        for file in sorted((ROOT / folder).glob("*")):
            if file.is_file():
                content = file.read_bytes()
                audit_files.append({"path": str(file.relative_to(ROOT)), "bytes": len(content),
                                    "sha256": hashlib.sha256(content).hexdigest()})
    artifact_files = [str(p.relative_to(ROOT)) for p in (ROOT / "artifacts").rglob("*") if p.is_file()]
    return {
        "commit": command("git", "rev-parse", "HEAD").stdout.strip(),
        "tracked_changes": command("git", "diff", "--name-only", "4121c42").stdout.splitlines(),
        "source_parse": {"parsed": parsed, "errors": errors},
        "dvc_missing_references": deps,
        "dvc_counts": dict(Counter(row["classification"] for row in deps)),
        "legacy_imports_in_src": imports,
        "audit_input_files": audit_files,
        "local_artifact_files": artifact_files,
        "external_artifacts": "UNVERIFIED: local inventory is not remote inventory",
        "limitations": ["AST imports do not resolve dynamic imports or external consumers",
                        "DVC producer declarations are not proof that stages execute correctly",
                        "Replacement paths are candidates; commands and output contracts still need migration"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = inventory()
    try:
        run = command("ruff", "check", "src", "tests", "--output-format", "json")
        diagnostics = json.loads(run.stdout)
        rows = []
        for diagnostic in diagnostics:
            path = str(Path(diagnostic["filename"]).relative_to(ROOT))
            rows.append({"path": path, "line": diagnostic["location"]["row"],
                         "code": diagnostic["code"], "message": diagnostic["message"],
                         "category": category(diagnostic["code"]),
                         "legacy": path.startswith(LEGACY)})
        (args.output / "ruff-classified.json").write_text(json.dumps(rows, indent=2) + "\n")
        report["ruff"] = {
            "version": command("ruff", "--version").stdout.strip(), "exit_code": run.returncode,
            "total": len(rows), "by_code": dict(Counter(r["code"] for r in rows)),
            "by_category": dict(Counter(r["category"] for r in rows)),
            "legacy_overlay": sum(r["legacy"] for r in rows),
            "canonical_including_legacy": sum(r["path"].startswith("src/medical_ai/") for r in rows),
            "dependency_errors": "Not measured by Ruff; see import/test collection evidence",
        }
    except (OSError, ValueError) as exc:
        report["ruff"] = {"status": "BLOCKED", "reason": str(exc)}
    (args.output / "static-inventory.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: report[k] for k in ("commit", "source_parse", "dvc_counts", "ruff")}, indent=2))


if __name__ == "__main__":
    main()
