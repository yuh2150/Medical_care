"""Render detailed handbook tables from actual source/schema/artifacts. Never invent execution evidence."""

import ast
import json

from scripts.build_graduation_inventory import ROOT, link, safe

BOOK = ROOT / "docs/graduation_handbook"
MARKER = "\n\n<!-- GENERATED EVIDENCE TABLES -->\n"


def table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "---|" * len(headers),
            *["| " + " | ".join(safe(v) for v in row) + " |" for row in rows],
        ]
    )


def append(name, text):
    path = BOOK / name
    original = path.read_text(encoding="utf-8").split(MARKER)[0]
    path.write_text(original + MARKER + text + "\n", encoding="utf-8")


def schema_example(schema, schemas, depth=0):
    if depth > 4:
        return None
    if "$ref" in schema:
        return schema_example(schemas[schema["$ref"].split("/")[-1]], schemas, depth + 1)
    if "default" in schema and schema["default"] is not None:
        return schema["default"]
    if schema.get("enum"):
        return schema["enum"][0]
    if schema.get("anyOf"):
        return schema_example(next((v for v in schema["anyOf"] if v.get("type") != "null"), {}), schemas, depth + 1)
    kind = schema.get("type")
    if kind == "object":
        return {
            k: schema_example(v, schemas, depth + 1)
            for k, v in schema.get("properties", {}).items()
            if k in schema.get("required", [])
        }
    if kind == "array":
        return [schema_example(schema.get("items", {}), schemas, depth + 1)]
    if kind in {"integer", "number"}:
        return schema.get("minimum", 1)
    if kind == "boolean":
        return False
    return "schema-example"


def main():
    inv = json.loads((BOOK / "evidence/repository_inventory.json").read_text(encoding="utf-8"))
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    by_file = {}
    for symbol in inv["symbols"]:
        by_file.setdefault(symbol["file"], []).append(symbol)
    inventory_rows = []
    for index, entry in enumerate(inv["files"], 1):
        name = entry["path"]
        category = (
            "canonical"
            if name.startswith("src/medical_ai/") and "/legacy/" not in name
            else ("legacy/compatibility" if name.startswith("src/") else name.split("/")[0])
        )
        symbols = by_file.get(name, [])
        purpose = next(
            (s["docstring"] for s in symbols if s["docstring"]),
            "Kiểm kê cấu trúc/hash; xem source trước khi kết luận runtime",
        )
        inventory_rows.append(
            [
                f"F{index:04}",
                category,
                link(name),
                purpose[:250],
                ", ".join(inv["imports"].get(name, [])[:8]),
                "; ".join(s["parameters"] for s in symbols[:2])[:200],
                "; ".join(s["returns"] for s in symbols[:3]),
                link(name),
                "Theo manifest/consumer, không suy từ tên file",
                "Xem test catalog",
                "STATIC_READ",
                "SHA256=" + entry["sha256"],
            ]
        )
    append(
        "00_PROJECT_MASTER_INVENTORY.md",
        "## Inventory toàn bộ file có ý nghĩa kỹ thuật\n\n"
        + table(
            [
                "ID",
                "Category",
                "Component",
                "Purpose",
                "Technology/Algorithm",
                "Input",
                "Output",
                "Source Code",
                "Dataset",
                "Testing",
                "Status",
                "Notes",
            ],
            inventory_rows,
        ),
    )
    (BOOK / "FILE_INVENTORY.md").write_text(
        "# File inventory\n\nMỗi file được đọc đầy đủ để hash/parse; không suy line coverage. Binary artifacts theo manifests riêng.\n\n"
        + table(["File", "Bytes", "SHA256"], [[link(r["path"]), r["bytes"], r["sha256"]] for r in inv["files"]]),
        encoding="utf-8",
    )
    dep_rows = []
    import_names = {
        "pillow": "PIL",
        "pyyaml": "yaml",
        "scikit-learn": "sklearn",
        "python-jose": "jose",
        "python-dotenv": "dotenv",
        "prometheus-client": "prometheus_client",
        "qdrant-client": "qdrant_client",
        "psycopg2-binary": "psycopg2",
    }
    for dep in inv["dependencies"]:
        token = import_names.get(dep["package"].lower(), dep["package"].replace("-", "_"))
        refs = [
            name
            for name, modules in inv["imports"].items()
            if any(m == token or m.startswith(token + ".") for m in modules)
        ]
        active = [p for p in refs if p.startswith("src/medical_ai/") and "/legacy/" not in p]
        classification = (
            "Active candidate / conditional adapter"
            if active
            else "Legacy imports"
            if any("legacy" in p for p in refs)
            else "Development/testing/training"
            if refs
            else "No direct static import found; CLI/transitive/unused not resolved"
        )
        dep_rows.append(
            [
                dep["package"],
                dep["constraint"],
                dep["installed_version"] or "not installed in base env",
                dep["declared_group"],
                classification,
                ", ".join(link(p) for p in refs[:5]),
                "Không tự đồng nhất với GPU env hoặc remote service version",
            ]
        )
    append(
        "01_COMPLETE_TECH_STACK.md",
        "## Constraints, installed versions và import evidence\n\n"
        + table(
            [
                "Package",
                "Constraint",
                "Installed (base env)",
                "Declared group",
                "Usage classification",
                "Source imports",
                "Limitation",
            ],
            dep_rows,
        )
        + "\n\n## Notebook inventory\n\n"
        + table(
            ["Notebook", "Code cells", "Historical executed cells", "Imports", "Current execution"],
            [
                [
                    link(r["path"]),
                    r.get("code_cells"),
                    r.get("executed_cells"),
                    ", ".join(r.get("imports", [])),
                    "NOT_EXECUTED",
                ]
                for r in inv["notebooks"]
            ],
        ),
    )
    # Tests: source assertions plus actual JUnit cases, including parametrization.
    definitions = {(r["file"], r["name"].split(".")[-1]): r for r in inv["test_definitions"]}
    test_rows = []
    for case in inv["executed_test_cases"]:
        filename = case["classname"].split(".RecoveryGuardrails")[0].replace(".", "/") + ".py"
        if not (ROOT / filename).exists():
            candidates = [
                p for p in by_file if p.startswith("tests/") and p.endswith(case["classname"].split(".")[-1] + ".py")
            ]
            filename = candidates[0] if candidates else filename
        function = case["name"].split("[")[0]
        definition = definitions.get((filename, function), {})
        fixture = ", ".join(definition.get("fixtures", [])) or "class setUp / inline fixtures; đọc source"
        runtime = (
            "PostgreSQL test / helm executable according to fixture"
            if "/integration/" in filename
            else "In-process or fixture adapters; actual backend only where fixture requires"
        )
        kind = (
            "integration"
            if "/integration/" in filename
            else "safety"
            if "/safety/" in filename
            else "unit/contract/regression"
        )
        expected = (
            "; ".join(definition.get("assertions", [])[:4]) or "unittest assertions/class helpers; xem exact source"
        )
        test_rows.append(
            [
                link(filename, definition.get("line")),
                case["name"],
                filename.split("/")[1] if "/" in filename else "unknown",
                kind,
                definition.get("docstring") or function.removeprefix("test_").replace("_", " "),
                fixture,
                ", ".join(definition.get("parameters", "").split(",")[:6]),
                expected,
                runtime,
                f"python -m pytest -q {filename} -k {function}",
                case["status"],
                case["source_junit"],
            ]
        )
    text = (
        "# Từng test case và evidence\n\nExpected Result trích assertions, không tự tạo execution outcomes. Parametrized cases có thể chung function. Runtime dependency là gợi ý từ file/fixture, không phải measured dependency tracing.\n\n"
        + table(
            [
                "Test File",
                "Test Name",
                "Module",
                "Test Type",
                "Purpose",
                "Fixture",
                "Input",
                "Expected Result",
                "Runtime Dependency",
                "Command",
                "Measured Status",
                "Evidence",
            ],
            test_rows,
        )
    )
    (BOOK / "TEST_CASE_CATALOG.md").write_text(text, encoding="utf-8")
    append(
        "17_COMPLETE_TESTING_HANDBOOK.md",
        f"## Latest measured JUnit\n\n{len(inv['executed_test_cases'])} cases trong receipt hiện tại.\n\n"
        + "Chi tiết từng case ở [TEST_CASE_CATALOG](TEST_CASE_CATALOG.md), assertions/mocks/helpers ở source index.\n\n"
        + table(
            ["Check", "Actual"], [[str(k), str(v)] for k, v in state["tasks"]["full_regression"]["details"].items()]
        ),
    )
    if "handbook_command_verification" in state["tasks"]:
        command_report = state["tasks"]["handbook_command_verification"]["details"]
        append(
            "20_COMPLETE_PROJECT_RUNBOOK.md",
            "## Selected commands actually executed\n\n"
            + table(
                ["Check", "Exact command", "Actual status", "Evidence", "Scope"],
                [
                    [
                        r["name"],
                        " ".join(r["command"]),
                        r["status"],
                        link(r["evidence"]) if "evidence" in r else r.get("reason"),
                        r.get("scope", "Blocked"),
                    ]
                    for r in command_report["commands"]
                ],
            )
            + (
                "\n\nDVC CLI đã kiểm chứng trong môi trường repro riêng; xem checkpoint về actual cache/force rebuild. Help/version không chứng minh mọi workflow live.\n"
                if any(r["name"] == "dvc_cli" and r["status"] == "VERIFIED" for r in command_report["commands"])
                else "\n\nDVC CLI chưa hoạt động trong environment được kiểm tra; không giả lập đã chạy DVC.\n"
            ),
        )
    # Complete HTTP contract reference.
    api = json.loads((BOOK / "evidence/openapi.json").read_text(encoding="utf-8"))
    schemas = api.get("components", {}).get("schemas", {})
    api_rows, sections = [], []
    for route in inv["api_routes"]:
        method, path, spec = route["method"], route["path"], route["openapi"]
        auth = "; ".join(route.get("authorization_calls", [])) or str(route["authentication"])
        body = spec.get("requestBody", {})
        responses = spec.get("responses", {})
        api_rows.append(
            [
                method,
                path,
                spec.get("summary", route["name"]),
                auth,
                str(body.get("content", {}))[:350] if body else str(spec.get("parameters", []))[:350],
                str(responses.get("200", {}))[:350],
                ", ".join(responses),
                link(route["file"], route["line"]),
                "SCHEMA_VERIFIED; positive end-to-end coverage xem matching tests/receipts",
            ]
        )
        media = body.get("content", {})
        query = {
            p["name"]: schema_example(p.get("schema", {}), schemas)
            for p in spec.get("parameters", [])
            if p.get("in") == "query" and p.get("required")
        }
        url = path
        for p in spec.get("parameters", []):
            if p.get("in") == "path":
                url = url.replace("{" + p["name"] + "}", "example-id")
        request_json = (
            schema_example(media.get("application/json", {}).get("schema", {}), schemas)
            if "application/json" in media
            else None
        )
        payload = json.dumps(request_json, ensure_ascii=False) if request_json is not None else None
        command = f'curl.exe -X {method} "$env:AI_BASE{url}" -H "Authorization: Bearer $env:API_TOKEN"'
        if query:
            from urllib.parse import urlencode

            command = command.replace(url + '"', url + "?" + urlencode(query) + '"')
        if payload:
            command += " -H 'Content-Type: application/json' --data-binary '@request.json'"
        elif "multipart/form-data" in media:
            filename = "sample.png" if path in {"/v1/predict", "/v1/jobs"} else "sample.pdf"
            command += f" -F 'file=@{filename}'"
        python_lines = ["import os, requests"]
        if "multipart/form-data" in media:
            python_lines += [
                f"with open({filename!r}, 'rb') as handle:",
                f"    response = requests.request({method!r}, os.environ['AI_BASE'] + {url!r},",
                "        headers={'Authorization': 'Bearer ' + os.environ['API_TOKEN']},",
                f"        params={query!r}, files={{'file': handle}}, timeout=30)",
            ]
        else:
            python_lines += [
                f"response = requests.request({method!r}, os.environ['AI_BASE'] + {url!r},",
                "    headers={'Authorization': 'Bearer ' + os.environ['API_TOKEN']},",
                f"    params={query!r}, json={request_json!r}, timeout=30)",
            ]
        python_lines += ["print(response.status_code)  # avoid logging patient payloads/tokens"]
        sections.extend(
            [
                f"## {method} {path}",
                "",
                f"Implementation: {link(route['file'], route['line'])}. Auth/scope calls: `{auth}`.",
                "",
                "Request schema (OpenAPI thật):",
                "```json",
                json.dumps(
                    {"parameters": spec.get("parameters", []), "requestBody": body}, indent=2, ensure_ascii=False
                ),
                "```",
                "",
                "Payload JSON dưới đây chỉ là **schema example**, không phải data/evidence y khoa và không đảm bảo vượt mọi business validator:",
                "```json",
                payload
                or '{"note":"Use multipart/path/query parameters from schema; no JSON body for this operation"}',
                "```",
                "",
                "Ghi payload vào request.json nếu cần; governance mutations chỉ được gọi bởi actor có thẩm quyền trên dữ liệu test riêng, không dùng để tự approve corpus:",
                "```powershell",
                command,
                "```",
                "",
                "Python example (không tự thực thi):",
                "```python",
                *python_lines,
                "```",
                "",
                "Response schemas (không giả lập response clinical đã chạy):",
                "```json",
                json.dumps(responses, indent=2, ensure_ascii=False),
                "```",
                "",
                "Error/safety: auth 401/403, resource/revision/input/dependency errors theo source; default corpus/provider có thể dẫn refusal. Chưa xác minh positive runtime của từng operation trong lượt schema export.",
                "",
            ]
        )
    (BOOK / "API_SCHEMA_REFERENCE.md").write_text(
        "# Toàn bộ HTTP operations\n\n"
        + table(
            [
                "Method",
                "Endpoint",
                "Purpose",
                "Auth",
                "Request",
                "Response",
                "Documented Codes",
                "Implementation",
                "Test Status",
            ],
            api_rows,
        )
        + "\n\n"
        + "\n".join(sections),
        encoding="utf-8",
    )
    append(
        "21_COMPLETE_AI_API_GUIDE.md",
        "## Operation index\n\n"
        + table(
            [
                "Method",
                "Endpoint",
                "Purpose",
                "Auth",
                "Request",
                "Response",
                "Error Codes",
                "Implementation",
                "Test Status",
            ],
            api_rows,
        ),
    )
    # Field dictionary for every domain/schema declaration plus actual HAM metadata.
    dictionary = []
    meanings = {
        "tenant_id": "Namespace/cách ly tổ chức",
        "document_id": "Định danh tài liệu/phiên bản theo context",
        "chunk_id": "Định danh source span/chunker version",
        "source_uri": "Địa chỉ nguồn phục vụ provenance",
        "approval_revision": "Revision quyết định governance cho revalidation/CAS",
        "review_revision": "Revision review assertion",
        "start": "Offset bắt đầu inclusive trong source được khai báo",
        "end": "Offset kết thúc exclusive",
        "surface": "Chuỗi entity mention phải khớp offset",
        "concept_id": "Namespace-bound identity",
        "entity_type": "Loại entity trong schema",
        "predicate": "Quan hệ canonical hoặc label native theo scope",
        "polarity": "ASSERTED/NEGATED/UNCERTAIN không được bỏ qua",
        "confidence": "Model score, không cấp approval",
        "quote": "Evidence nguyên văn kiểm tra exact substring",
        "chunk_sha256": "SHA256 nội dung chunk",
        "namespace": "Nguồn identifier, không mặc nhiên licensed/reviewed",
        "ontology_version": "Phiên bản terminology/ontology",
        "linking_status": "NIL/CANDIDATE/VERIFIED theo policy",
        "subject": "Actor hoặc subject concept tùy model; đọc class",
        "object": "Object concept endpoint",
        "request_id": "Request identity/correlation",
        "roles": "Quyền vai trò từ authenticated context",
        "scopes": "Action permissions, server-bound",
        "message": "Nội dung yêu cầu, có thể nhạy cảm, không raw persist mặc định",
        "status": "Trạng thái workflow/use case trong class",
        "version": "Phiên bản giá trị/artifact, không luôn approval revision",
    }
    for name in inv["imports"]:
        if not (
            name.startswith("src/medical_ai/")
            and any(x in name for x in ("/domain/", "/schemas/", "/hitl/models", "/core/settings"))
        ):
            continue
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8-sig"))
        for cls in (x for x in ast.walk(tree) if isinstance(x, ast.ClassDef)):
            for field in (x for x in cls.body if isinstance(x, ast.AnnAssign) and isinstance(x.target, ast.Name)):
                field_name = field.target.id
                value = ast.unparse(field.value) if field.value else "required/no default"
                if any(word in field_name for word in ("secret", "password", "api_key", "encryption_key")):
                    value = "REDACTED configuration/default; never display actual secrets"
                dictionary.append(
                    [
                        cls.name,
                        field_name,
                        ast.unparse(field.annotation),
                        meanings.get(
                            field_name, "Field trong typed contract này; semantics theo class/method consumers"
                        ),
                        value[:220],
                        "Theo default/schema validator",
                        ", ".join(ast.unparse(d) for d in cls.decorator_list)
                        or "Pydantic/dataclass and downstream checks",
                        link(name, field.lineno),
                    ]
                )
    ham = {
        "lesion_id": ("str", "Nhóm tổn thương cho split", "HAM_..."),
        "image_id": ("str", "Một ảnh, khác lesion group", "ISIC_..."),
        "dx": ("str", "Diagnosis class trong7labels", "nv"),
        "dx_type": ("str", "Phương thức xác định nhãn nguồn", "xem rawmetadata"),
        "age": ("float/null", "Tuổi có thể missing", "không giả imputation"),
        "sex": ("str", "Metadata giới tính theo nguồn", "xem rawmetadata"),
        "localization": ("str", "Vị trí cơ thể theo nguồn", "xem rawmetadata"),
        "image_path": ("str", "Đường dẫn local trongmanifest", "pathphụthuộcmáy"),
        "image_sha256": ("str", "Hash bytes ảnh chống duplicateleakage", "64hex"),
    }
    dictionary += [
        [
            "HAM10000",
            key,
            kind,
            meaning,
            example,
            "Theo source + split audit",
            "Manifest audit/class mapping",
            link("scripts/prepare_skin_dataset.py"),
        ]
        for key, (kind, meaning, example) in ham.items()
    ]
    (BOOK / "DATA_DICTIONARY.md").write_text(
        "# Data dictionary\n\nField declarations từ source thật; example/default không phải runtime result. Các field mơ hồ phải đọc class scope, không tự gán semantics y khoa.\n\n"
        + table(
            ["Dataset/Schema", "Field", "Data Type", "Meaning", "Example/default", "Required", "Validation", "Used By"],
            dictionary,
        ),
        encoding="utf-8",
    )
    manifest = json.loads((ROOT / "artifacts/knowledge/v2/manifest.json").read_text(encoding="utf-8"))
    corpus_rows = [
        [
            r["source_id"],
            r["publisher"],
            r["language"],
            r["specialty"],
            r["license_id"],
            r.get("characters"),
            r["approval_status"],
            r["text_sha256"],
            r["url"],
        ]
        for r in manifest["records"]
    ]
    bench_rows = []
    for path in sorted((ROOT / "benchmarks").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        bench_rows.append(
            [
                link(str(path.relative_to(ROOT))),
                len(payload.get("cases", [])),
                ", ".join(payload),
                "Synthetic engineering benchmark; not clinician gold",
            ]
        )
    append(
        "04_COMPLETE_DATASET_HANDBOOK.md",
        "## Source-by-source corpus inventory\n\n"
        + table(
            [
                "Source",
                "Publisher",
                "Language",
                "Specialty",
                "Licence",
                "Characters",
                "Approval",
                "Normalized SHA256",
                "Origin URL",
            ],
            corpus_rows,
        )
        + "\n\n## Synthetic benchmark files\n\n"
        + table(["File", "Actual case count", "Schema keys", "Scope"], bench_rows)
        + "\n\n## Complete field dictionary\n\n[DATA_DICTIONARY](DATA_DICTIONARY.md) ghi từng field, type, validation/default và source.\n",
    )
    print(
        json.dumps(
            {
                "file_inventory": len(inventory_rows),
                "test_cases": len(test_rows),
                "api_operations": len(api_rows),
                "dictionary_fields": len(dictionary),
                "corpus_sources": len(corpus_rows),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
