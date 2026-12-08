"""Incrementally refresh changed source/JUnit inventory and measured handbook notes; never performs a new repository audit."""

import ast
import json
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from hashlib import sha256

from scripts.build_graduation_inventory import ROOT, link, safe
from scripts.knowledge_graph_status import update_graph_checkpoint
from scripts.project_status import record_task

CHANGED = [
    "src/medical_ai/knowledge_graph/application/relation_development.py",
    "src/medical_ai/knowledge_graph/infrastructure/postgres.py",
    "src/medical_ai/rag/application/graph_retrieval.py",
    "src/medical_ai/agents/tools/knowledge_graph_tool.py",
    "scripts/run_relation_development_v3.py",
    "scripts/train_contextual_relation_classifier.py",
    "scripts/reproduce_relation_pipeline.py",
    "scripts/verify_graph_concurrency.py",
    "scripts/verify_graph_outcomes.py",
    "scripts/verify_handbook_commands.py",
    "scripts/build_agent_chat_functional_audit.py",
    "scripts/verify_knowledge_http.py",
    "src/medical_ai/api/schemas/rag.py",
    "tests/agents/test_ai01_rag_agent_e2e.py",
    "docs/graduation_handbook/evidence/agent_chat_functional_audit.json",
    "scripts/finalize_ai_evidence.py",
    "scripts/knowledge_runtime.py",
    "scripts/live_http_fault.py",
    "scripts/run_knowledge_experiment.py",
    "scripts/synchronize_medical_knowledge.py",
    "scripts/run_retrieval_development.py",
    "scripts/verify_live_rag.py",
    "scripts/verify_skin_api_v2.py",
    "scripts/run_project_validation.py",
    "infrastructure/compose/ai.integration.yaml",
    "docs/graduation_handbook/02_SYSTEM_ARCHITECTURE_EXPLAINED.md",
    "docs/graduation_handbook/20_COMPLETE_PROJECT_RUNBOOK.md",
    "scripts/sync_technical_checkpoint.py",
    "scripts/assess_ai_completion.py",
    "scripts/render_graduation_appendices.py",
    "scripts/run_project_validation.py",
    "tests/knowledge_graph/test_relation_development_v3.py",
    "configs/repro/requirements.in",
    "configs/repro/requirements.lock",
    "configs/ai_execution_scope.json",
    ".gitignore",
    ".dvcignore",
]
BOOK = ROOT / "docs/graduation_handbook"
TAG = "\n\n<!-- TECHNICAL_EXECUTION_UPDATE -->\n"


def main():
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    inv = json.loads((BOOK / "evidence/repository_inventory.json").read_text(encoding="utf-8"))
    inv["symbols"] = [r for r in inv["symbols"] if r["file"] not in CHANGED]
    inv["test_definitions"] = [r for r in inv["test_definitions"] if r["file"] not in CHANGED]
    inv["files"] = [r for r in inv["files"] if r["path"] not in CHANGED]
    changed_symbols = []
    for name in CHANGED:
        path = ROOT / name
        raw = path.read_bytes()
        inv["files"].append({"path": name, "bytes": len(raw), "sha256": sha256(raw).hexdigest()})
        if path.suffix != ".py":
            continue
        tree = ast.parse(raw.decode("utf-8-sig"))
        inv["imports"][name] = sorted(
            {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        )

        def walk(body, parent="", file_name=name):
            for node in body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    row = {
                        "file": file_name,
                        "name": parent + node.name,
                        "line": node.lineno,
                        "end_line": node.end_lineno,
                        "kind": type(node).__name__,
                        "docstring": ast.get_docstring(node) or "",
                        "parameters": ast.unparse(node.args)
                        if hasattr(node, "args")
                        else ",".join(ast.unparse(b) for b in node.bases),
                        "returns": ast.unparse(node.returns) if getattr(node, "returns", None) else "",
                        "return_expressions": sorted(
                            {
                                ast.unparse(n.value)[:220]
                                for n in ast.walk(node)
                                if isinstance(n, ast.Return) and n.value
                            }
                        ),
                        "calls": sorted({ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}),
                        "raises": sorted(
                            {ast.unparse(n.exc)[:180] for n in ast.walk(node) if isinstance(n, ast.Raise) and n.exc}
                        ),
                        "decorators": [ast.unparse(d) for d in node.decorator_list],
                    }
                    inv["symbols"].append(row)
                    changed_symbols.append(row)
                    if file_name.startswith("tests/") and node.name.startswith("test_"):
                        inv["test_definitions"].append(
                            {
                                **row,
                                "fixtures": [a.arg for a in node.args.args],
                                "assertions": [
                                    ast.unparse(n.test)[:300] for n in ast.walk(node) if isinstance(n, ast.Assert)
                                ],
                            }
                        )
                    if isinstance(node, ast.ClassDef):
                        walk(node.body, parent + node.name + ".", file_name=file_name)

        walk(tree.body)
    junit = next(ROOT / p for p in state["tasks"]["full_regression"]["evidence"] if p.endswith("junit.xml"))
    inv["executed_test_cases"] = [
        {
            "classname": c.attrib.get("classname"),
            "name": c.attrib.get("name"),
            "seconds": float(c.attrib.get("time", 0)),
            "status": "PASS" if len(c) == 0 else next(iter(c)).tag.upper(),
            "source_junit": str(junit.relative_to(ROOT)),
        }
        for c in ET.parse(junit).getroot().iter("testcase")
    ]
    inv["counts"].update(
        files_read=len(inv["files"]),
        python_files=len(inv["imports"]),
        symbols=len(inv["symbols"]),
        test_definitions=len(inv["test_definitions"]),
        executed_test_cases=len(inv["executed_test_cases"]),
    )
    inv["incremental_update"] = {
        "at": datetime.now(UTC).isoformat(),
        "files": CHANGED,
        "scope": "Only explicitly changed source and latest completed JUnit were re-read; previous baseline inventory retained",
    }
    (BOOK / "evidence/repository_inventory.json").write_text(
        json.dumps(inv, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    index = BOOK / "SOURCE_SYMBOL_INDEX.md"
    lines = [
        line
        for line in index.read_text(encoding="utf-8").splitlines()
        if not any("[" + p + "](" in line for p in CHANGED)
    ]
    for s in changed_symbols:
        if s["file"].startswith("tests/"):
            continue
        values = [
            link(s["file"], s["line"]),
            s["name"],
            s["docstring"] or "Luồng xử lý xem calls",
            s["parameters"],
            s["returns"] or ";".join(s["return_expressions"][:3]),
            "Static dispatch chưa resolve",
            ",".join(s["calls"][:12]),
            "Xem latest test catalog",
            ",".join(s["raises"][:5]),
        ]
        lines.append(
            "| "
            + " | ".join(
                safe(v) if i == 0 else safe(v).replace("[", "&#91;").replace("]", "&#93;") for i, v in enumerate(values)
            )
            + " |"
        )
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"incremental_files": len(CHANGED), "counts": inv["counts"]}), flush=True)


def write_notes():
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    kg = state["knowledge_graph"]
    model = json.loads((ROOT / kg["contextual_relation_classifier"]).read_text())
    ablation = json.loads((ROOT / kg["relation_context_development"]).read_text())
    dvc = json.loads((ROOT / kg["dvc_reproduction"]).read_text())
    concurrent = json.loads((ROOT / kg["graph_concurrency"]).read_text())
    outcomes = json.loads((ROOT / kg["graph_typed_outcomes"]).read_text())
    m = model["selected"]
    corrected = ablation["diagnosis"]["old_encoder_exact_pr_threshold"]
    text = f"""## Checkpoint kỹ thuật mới nhất

Các đoạn mô tả encoder cũ/DVC chưa cài phía trên là lịch sử; kết quả dưới đây cập nhật lượt thực thi mới.

- Giữ cùng100tài liệu development và nhãn published: encoder cũ fixedgridF1=0,0952; sửa đúng PRoperatingpoint trên cùng predictions cho F1={corrected["f1"]:.4f}, precision={corrected["precision"]:.4f}. Đây là threshold model, không phải hạ qualitygate.
- Classifier context giữ tên thực thể và typed markers, chỉ train trên context hợp lệ; phân biệt Association/Positive/Negative cùng NONE/OTHER thay vì gộp nhãn. Sau 3 epochs, development F1={m["f1"]:.4f}, precision={m["precision"]:.4f}, recall={m["recall"]:.4f}. Cao hơn baseline0,1545 nhưng gateprecision0,95 chưa đạt; chưa có holdout mới và không promote. {link(kg["contextual_relation_classifier"])}
- TFIDF/multiwindow/frozenBiomed ablations cũng được lưu, kể cả không cải thiện. Annotationgold không sửa; document-level relation và thiếu local span không được tự relabelnegative. {link(kg["relation_context_development"])}
- DVC{dvc["dvc_version"]} trong `.venv-dvc` có lock với packagehashes; no-oplockunchanged, actualcachecheckout và forcedrebuild byte-identical đã kiểm chứng. Scope là CPUrelationtrain/dev trong workspace no-SCM cô lập, không phải fullrootlegacyskinpipeline/GPUbitwise/remotebackup. Cache dùng đường dẫn ngắn trongworkspace để tránh lỗiWindowslongpath. {link(kg["dvc_reproduction"])}
- Ba worker xử lý{concurrent["outbox"]["events"]}actualdraft-cloneevents:delivered={concurrent["outbox"]["delivered"]},attempts={concurrent["outbox"]["attempts"]},Neo4jcount={concurrent["neo4j_assertions"]}. Chưa chứng minh long-livedscheduler hoặc approvedclinicaloperations. {link(kg["graph_concurrency"])}
- GraphTool phân biệt thiếu evidence, dependency_error, timeout và conflict. Conflict yêu cầu review/refuse; không dùng fallback để bỏ qua conflict. Lỗi dependency có thể fallback Dense có giới hạn và giữ scope. Actual PG/Neo4j unavailable-connection outcome={outcomes["unavailable_trace"]["decision"]}; conflict cases là protocol fixtures, không giả clinical approval. {link(kg["graph_typed_outcomes"])}
- Dense vẫn baseline; GraphRAG defaultoff, corpus/assertions không tự approve, provider không bypass, skintraining paused/ABSTAINED. NER/linking/oldholdout scores không được gán cho modelmới. Engineering completion dùng nguyênrubric/weights, không tăng điểm bằng test/filecounts.
"""
    for name in [
        "01_COMPLETE_TECH_STACK.md",
        "07_RAG_FROM_ZERO_TO_ADVANCED.md",
        "08_KNOWLEDGE_GRAPH_AND_GRAPHRAG_EXPLAINED.md",
        "09_AI_AGENT_LANGGRAPH_EXPLAINED.md",
        "10_MACHINE_LEARNING_AND_DEEP_LEARNING.md",
        "15_MLOPS_AND_INFRASTRUCTURE.md",
        "18_AI_EVALUATION_AND_METRICS.md",
        "19_RESEARCH_CONTRIBUTIONS_AND_HIGHLIGHTS.md",
        "20_COMPLETE_PROJECT_RUNBOOK.md",
        "25_FINAL_AI_PROJECT_STATUS.md",
    ]:
        path = BOOK / name
        path.write_text(path.read_text(encoding="utf-8").split(TAG)[0] + TAG + text, encoding="utf-8")
    path = BOOK / "23_THESIS_DEFENSE_QUESTIONS_AND_ANSWERS.md"
    path.write_text(
        path.read_text(encoding="utf-8").split(TAG)[0]
        + TAG
        + """## Cập nhật khi trả lời câu hỏi về model mới và DVC

Encoder2epochsF1development0,0952 là experiment cũ. Classifiercontextual3epochs mới đạtF1development0,2014, precision0,1505; chưa đạtgate0,95 và chưa có holdoutmới nên không promote. DVC CLI3.67.1 đã chạy trong envriêng và kiểm chứng reproducibility CPUrelationpipeline; rootlegacyskinpipeline/remoteDVC vẫn không được coi đã verified. Các câu trả lời lịch sử phải được đọc cùng cập nhật này.
""",
        encoding="utf-8",
    )
    classification = kg["blocker_classification"]
    classification["KG-010"]["technical"] = [
        "Bounded3worker PG/Neo4j delivery verified; long-lived scheduling/operating acceptance remains unvalidated"
    ]
    classification["KG-013"]["technical"] = [
        "Typed graph outcomes/negative paths verified; approved clinical multi-turn task quality remains unvalidated"
    ]
    classification["KG-006"]["technical"] = [
        f"New development nativeAssociationF1={m['f1']:.4f}/precision={m['precision']:.4f}; canonicalprecisiongate/independentnewholdout remain unmet"
    ]
    update_graph_checkpoint(blocker_classification=classification)
    result = {
        "updated_at": datetime.now(UTC).isoformat(),
        "relation_model": kg["contextual_relation_classifier"],
        "dvc": kg["dvc_reproduction"],
        "concurrency": kg["graph_concurrency"],
        "typed_outcomes": kg["graph_typed_outcomes"],
        "clinical_approvals": 0,
        "graph_default_enabled": False,
    }
    evidence = BOOK / "evidence/technical_execution_update.json"
    evidence.write_text(json.dumps(result, indent=2), encoding="utf-8")
    record_task(
        "technical_checkpoint_handbook_sync",
        "COMPLETED",
        acceptance=[
            "Incremental changed-source/JUnit update only",
            "Actual new metrics and DVC/concurrency scope synchronized",
            "Historical held results not relabelled or tuned",
        ],
        evidence=[str(evidence.relative_to(ROOT)), "docs/graduation_handbook/README.md"],
        details=result,
    )


if __name__ == "__main__":
    import sys

    write_notes() if "--notes" in sys.argv else main()
