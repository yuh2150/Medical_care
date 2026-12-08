"""Read repository source/configuration and export traceable AST/test/API inventories, without importing legacy modules."""

import ast
import importlib.metadata
import json
import os
import re
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/graduation_handbook/evidence"


def safe(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def link(path, line=None):
    target = (ROOT / path).as_posix() + (":" + str(line) if line else "")
    return f"[{path}]({target})"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    listing = subprocess.run(
        [
            "rg",
            "--files",
            "--hidden",
            "-g",
            "!.git/**",
            "-g",
            "!.venv*/**",
            "-g",
            "!.cache/**",
            "-g",
            "!.tools/**",
            "-g",
            "!artifacts/**",
            "-g",
            "!logs/**",
            "-g",
            "!mlruns/**",
            "-g",
            "!__pycache__/**",
            "-g",
            "!.env",
            "-g",
            "!.aws/**",
            "-g",
            "!docs/graduation_handbook/**",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    paths = sorted(Path(p).as_posix() for p in listing.stdout.splitlines())
    files, symbols, imports, tests, notebooks, configurations = [], [], {}, [], [], []
    for name in paths:
        path = ROOT / name
        if path.is_dir() or "__pycache__" in path.parts:
            continue
        raw = path.read_bytes()
        files.append({"path": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest()})
        if path.suffix == ".py":
            source = raw.decode("utf-8-sig")
            try:
                tree = ast.parse(source)
            except SyntaxError as exc:
                configurations.append({"path": name, "parse_error": str(exc)})
                continue
            imports[name] = sorted(
                {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
                | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            )

            def walk(body, parent="", file_name=name):
                for node in body:
                    if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                        qualified = parent + node.name
                        calls = sorted({ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)})
                        row = {
                            "file": file_name,
                            "name": qualified,
                            "line": node.lineno,
                            "end_line": node.end_lineno,
                            "kind": type(node).__name__,
                            "docstring": ast.get_docstring(node) or "",
                            "parameters": ast.unparse(node.args)
                            if hasattr(node, "args")
                            else ", ".join(ast.unparse(b) for b in node.bases),
                            "returns": ast.unparse(node.returns) if getattr(node, "returns", None) else "",
                            "return_expressions": sorted(
                                {
                                    ast.unparse(n.value)[:220]
                                    for n in ast.walk(node)
                                    if isinstance(n, ast.Return) and n.value
                                }
                            ),
                            "calls": calls,
                            "raises": sorted(
                                {ast.unparse(n.exc)[:180] for n in ast.walk(node) if isinstance(n, ast.Raise) and n.exc}
                            ),
                            "decorators": [ast.unparse(d) for d in node.decorator_list],
                        }
                        symbols.append(row)
                        if file_name.startswith("tests/") and node.name.startswith("test_"):
                            tests.append(
                                {
                                    **row,
                                    "fixtures": [a.arg for a in node.args.args],
                                    "assertions": [
                                        ast.unparse(n.test)[:300] for n in ast.walk(node) if isinstance(n, ast.Assert)
                                    ],
                                }
                            )
                        if isinstance(node, ast.ClassDef):
                            walk(node.body, qualified + ".", file_name=file_name)

            walk(tree.body)
        elif path.suffix == ".ipynb":
            try:
                nb = json.loads(raw)
                cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
                notebooks.append(
                    {
                        "path": name,
                        "code_cells": len(cells),
                        "executed_cells": sum(c.get("execution_count") is not None for c in cells),
                        "imports": sorted(
                            set(
                                re.findall(
                                    r"(?:from|import)\s+([\w.]+)",
                                    "\n".join("".join(c.get("source", [])) for c in cells),
                                )
                            )
                        ),
                        "execution_in_this_turn": False,
                    }
                )
            except (ValueError, TypeError):
                notebooks.append({"path": name, "parse_status": "unreadable"})
        elif (
            path.suffix in {".yaml", ".yml", ".json", ".toml", ".sql", ".sh", ".ps1", ".md", ".txt"}
            or "Dockerfile" in path.name
        ):
            # Read and fingerprint complete text. Do not serialize environment variable values or secrets.
            configurations.append({"path": name, "lines": len(raw.splitlines()), "sha256": sha256(raw).hexdigest()})
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    installed = {
        d.metadata["Name"].lower(): d.version for d in importlib.metadata.distributions() if d.metadata["Name"]
    }
    dependencies = []
    for group, requirements in [
        ("runtime_declared", project["project"]["dependencies"]),
        *project["dependency-groups"].items(),
    ]:
        for requirement in requirements:
            if not isinstance(requirement, str):
                continue
            package = re.split(r"[<>=\[!~; ]", requirement)[0]
            dependencies.append(
                {
                    "package": package,
                    "constraint": requirement,
                    "declared_group": group,
                    "installed_version": installed.get(package.lower()),
                    "note": "Declaration/installation is not proof of executed runtime reachability",
                }
            )
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    junit = next((ROOT / p for p in state["tasks"]["full_regression"]["evidence"] if p.endswith("junit.xml")), None)
    executed = []
    if junit and junit.exists():
        for case in ET.parse(junit).getroot().iter("testcase"):
            executed.append(
                {
                    "classname": case.attrib.get("classname"),
                    "name": case.attrib.get("name"),
                    "seconds": float(case.attrib.get("time", 0)),
                    "status": "PASS" if len(case) == 0 else next(iter(case)).tag.upper(),
                    "source_junit": str(junit.relative_to(ROOT)),
                }
            )
    # Only register canonical HTTP adapters, with no external service/model constructor.
    # This is an API schema/HTTP boundary check, not proof of end-to-end clinical runtime.
    os.environ.update(ENVIRONMENT="local", DEV_AUTH_BYPASS="false", OTEL_TRACING_ENABLED="false")
    from fastapi.testclient import TestClient

    from medical_ai.api.app import create_api_application

    app = create_api_application(SimpleNamespace())
    openapi = app.openapi()
    client = TestClient(app)
    boundary_checks = [
        {"method": "GET", "path": "/health/live", "expected": 200, "actual": client.get("/health/live").status_code},
        {
            "method": "POST",
            "path": "/v1/rag/chat",
            "expected": 401,
            "actual": client.post("/v1/rag/chat", json={}).status_code,
        },
    ]
    route_sources = {}
    for name in imports:
        if not name.startswith("src/medical_ai/api/"):
            continue
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8-sig"))
        prefix = ""
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "APIRouter":
                prefix = next((ast.literal_eval(k.value) for k in node.keywords if k.arg == "prefix"), "")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for decorator in node.decorator_list:
                if (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr in {"get", "post", "put", "delete", "patch"}
                    and decorator.args
                    and isinstance(decorator.args[0], ast.Constant)
                ):
                    route_sources[(decorator.func.attr, prefix + decorator.args[0].value)] = {
                        "name": node.name,
                        "file": name,
                        "line": node.lineno,
                        "authorization_calls": [
                            ast.unparse(n)
                            for n in ast.walk(node)
                            if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name)
                            and (n.func.id.startswith("require_") or n.func.id.startswith("_authorize"))
                        ],
                    }
    routes = []
    for path, operations in openapi["paths"].items():
        for method, spec in operations.items():
            if method not in {"get", "post", "put", "delete", "patch", "options", "head"}:
                continue
            routes.append(
                {
                    "method": method.upper(),
                    "path": path,
                    **route_sources.get(
                        (method, path), {"name": spec.get("operationId"), "file": "unresolved", "line": None}
                    ),
                    "openapi": spec,
                    "authentication": spec.get("security", []),
                    "runtime_verified": False,
                }
            )
    if any(x["actual"] != x["expected"] for x in boundary_checks):
        raise RuntimeError("Canonical HTTP boundary check failed")
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": "Structural full text/AST inventory with selected manual runtime traces; no file-count completion scoring",
        "files": files,
        "symbols": symbols,
        "imports": imports,
        "test_definitions": tests,
        "executed_test_cases": executed,
        "notebooks": notebooks,
        "configuration_documents": configurations,
        "dependencies": dependencies,
        "api_routes": routes,
        "http_boundary_checks": boundary_checks,
        "counts": {
            "files_read": len(files),
            "python_files": len(imports),
            "symbols": len(symbols),
            "test_definitions": len(tests),
            "executed_test_cases": len(executed),
            "routes": len(routes),
        },
    }
    (OUT / "repository_inventory.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "openapi.json").write_text(json.dumps(openapi, indent=2, ensure_ascii=False), encoding="utf-8")
    # Exhaustive per-symbol appendix; call edges are static candidates, not dynamic coverage.
    callers = defaultdict(list)
    for symbol in symbols:
        for callee in symbol["calls"]:
            callers[callee.split(".")[-1]].append(symbol["name"])
    lines = [
        "# Phụ lục symbol và call sites",
        "",
        "Trích AST thực tế. Caller theo tên là ứng viên tĩnh, không chứng minh dispatch runtime. Không đo line coverage.",
        "",
        "| File | Class/Function | Responsibility | Input | Output | Called By | Calls | Tests | Explanation |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in symbols:
        if s["file"].startswith("tests/"):
            continue
        test_refs = [t["name"] for t in tests if s["name"].split(".")[-1] in " ".join(t["calls"])]
        purpose = s["docstring"] or (
            "Model/schema" if s["kind"] == "ClassDef" else "Luồng xử lý: " + ", ".join(s["calls"][:4])
        )
        values = [
            link(s["file"], s["line"]),
            s["name"],
            purpose,
            s["parameters"],
            s["returns"] or "; ".join(s["return_expressions"][:3]),
            ", ".join(callers.get(s["name"].split(".")[-1], [])[:8]),
            ", ".join(s["calls"][:12]),
            ", ".join(test_refs[:6]) or "Chưa ánh xạ trực tiếp bằng tên",
            "Raises: " + ", ".join(s["raises"][:5]),
        ]
        lines.append(
            "| "
            + " | ".join(
                safe(v) if index == 0 else safe(v).replace("[", "&#91;").replace("]", "&#93;")
                for index, v in enumerate(values)
            )
            + " |"
        )
    (OUT.parent / "SOURCE_SYMBOL_INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"counts": result["counts"], "http_boundary_checks": boundary_checks}), flush=True)


if __name__ == "__main__":
    main()
