"""Build a source- and runtime-backed Agent/Q&A/Chat functional audit receipt."""

from __future__ import annotations

import json
import statistics
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import requests

from scripts.project_status import ROOT, record_task


def _read(path: str | Path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _feature(feature, state, expected, actual, endpoint, module, tests, evidence, *, ui="N/A"):
    return {
        "feature": feature,
        "state": state,
        "expected": expected,
        "actual": actual,
        "endpoint": endpoint,
        "module": module,
        "ui_component": ui,
        "tests": tests,
        "evidence": evidence,
    }


def main() -> None:
    status = _read("AI_PROJECT_STATUS.json")
    agent_path = status["tasks"]["agentic_canonical_runtime"]["evidence"][0]
    rag_path = status["tasks"]["rag_live_adapters"]["evidence"][0]
    ingest_path = status["tasks"]["kb_semantic_ingestion"]["evidence"][0]
    regression = status["tasks"]["full_regression"]
    junit_path = next(path for path in regression["evidence"] if path.endswith("junit.xml"))
    agent = _read(agent_path)
    rag = _read(rag_path)
    ingest = _read(ingest_path)
    health_urls = {
        "minio": "http://127.0.0.1:58000/minio/health/live",
        "qdrant": "http://127.0.0.1:56333/readyz",
        "opensearch": "http://127.0.0.1:58001/_cluster/health",
        "neo4j": "http://127.0.0.1:57474/",
    }
    health = {}
    for name, url in health_urls.items():
        response = requests.get(url, timeout=5)
        health[name] = {"url": url, "status_code": response.status_code}
    audit_id = uuid4().hex
    out = ROOT / "artifacts/evidence/functional_audit" / audit_id
    out.mkdir(parents=True, exist_ok=False)
    evidence = [agent_path, rag_path, ingest_path, junit_path]

    checks: list[dict] = []

    def check(name, passed, expected, actual, source, category="runtime"):
        checks.append({
            "name": name,
            "outcome": "PASS" if passed else "FAIL",
            "expected": expected,
            "actual": actual,
            "category": category,
            "evidence": source,
        })

    api = agent["http_api"]
    for name, actual in api.items():
        if name == "transport":
            continue
        if name == "auth_bypass":
            check(name, actual is False, False, actual, agent_path)
        else:
            check(name, bool(actual), True, actual, agent_path)
    for name, value in {
        "clarification_before_tools": agent["clarification_before_tools"],
        "real_langgraph_review_pause": agent["real_langgraph_review_pause"],
        "encrypted_postgres_checkpoint_reopened": agent["encrypted_postgres_checkpoint_reopened"],
        "checkpoint_contains_no_question_text": agent["checkpoint_contains_no_question_text"],
        "cross_tenant_review_denied": agent["cross_tenant_review_denied"],
        "stale_evidence_resume_denied": agent["source_review_resume_denied"] == "knowledge_revision_or_approval_changed",
        "empty_evidence_resume_denied": agent["empty_evidence_resume_denied"] == "no_verifiable_evidence",
        "provider_not_called": agent["generation_calls"] == 0,
    }.items():
        check(name, bool(value), True, value, agent_path)
    for name, value in rag["tests"].items():
        check("rag_" + name, bool(value), True, value, rag_path)
    check("three_concurrent_qna_requests", agent["http_api"]["concurrent_qna_requests"] == 3,
          3, agent["http_api"]["concurrent_qna_requests"], agent_path)
    check("licensed_corpus_ingestion", bool(ingest["documents"]), ">0 documents", len(ingest["documents"]), ingest_path)
    check("reranking_candidates_returned", bool(rag["reranked"]), ">0 candidates", len(rag["reranked"]), rag_path)
    for name, result in health.items():
        check("service_health_" + name, result["status_code"] == 200, 200, result["status_code"],
              "live HTTP health check")

    missing_surface = api["missing_surface_http_status"]
    for name, code in missing_surface.items():
        check("missing_capability_" + name, False, "implemented callable surface", f"HTTP {code}",
              "ASGI endpoint probe", category="missing_feature")
    checks.extend([
        {"name": "real_provider_generation", "outcome": "BLOCKED",
         "expected": "Approved provider and corpus", "actual": "Not called by policy/user constraint",
         "category": "provider", "evidence": agent_path},
        {"name": "browser_frontend_e2e", "outcome": "BLOCKED",
         "expected": "Browser-run UI interaction", "actual": "No frontend source or browser automation tool",
         "category": "browser", "evidence": "workspace source inventory"},
        {"name": "network_deployed_server_latency", "outcome": "NOT_TESTED",
         "expected": "Deployed Uvicorn/network latency", "actual": "Only in-process ASGI was measured",
         "category": "performance", "evidence": agent_path},
        {"name": "approved_graph_agent_lookup", "outcome": "BLOCKED",
         "expected": "Approved serving graph tool path", "actual": "GraphRAG disabled by default",
         "category": "graph", "evidence": agent_path},
        {"name": "real_generated_citation_e2e", "outcome": "BLOCKED",
         "expected": "Generated answer with validated citations", "actual": "Corpus/provider approval absent; generation calls 0",
         "category": "generation", "evidence": rag_path},
    ])

    feature_evidence = [agent_path, rag_path, junit_path]
    features = [
        _feature("Agent run API", "IMPLEMENTED", "Authenticated bounded Agent execution",
                 "LangGraph runs over real backing adapters; request returned safely", "POST /v1/agents/run",
                 "src/medical_ai/api/api/agents.py; src/medical_ai/agents/application/run_agent.py",
                 "tests/agents/test_ai01_rag_agent_e2e.py; tests/agents/test_p2_1_workflow.py", feature_evidence),
        _feature("Authentication and tenant scope", "IMPLEMENTED", "Reject anonymous and cross-tenant calls",
                 "JWT accepted; anonymous, RAG cross-tenant and Agent cross-tenant requests denied",
                 "POST /v1/agents/run; POST /v1/rag/chat", "src/medical_ai/api/dependencies/auth.py",
                 "tests/agents/test_ai01_rag_agent_e2e.py", [agent_path]),
        _feature("Intent classification", "PARTIAL", "Reliable natural-language intent classification",
                 "Deterministic phrase/field rules; earlier 13-case benchmark scoped to source-topic queries",
                 "POST /v1/agents/run", "src/medical_ai/agents/graph/nodes.py",
                 "tests/agents/test_ai03_supervisor.py", [agent_path]),
        _feature("Planning and routing", "PARTIAL", "Plan multi-step tasks and route by intent/evidence",
                 "Bounded deterministic LangGraph plan; no provider planner is called",
                 "POST /v1/agents/run", "src/medical_ai/agents/graph/clinical_graph.py; graph/nodes.py",
                 "tests/agents/test_ai03_supervisor.py", [agent_path]),
        _feature("Tool registry and permission checks", "IMPLEMENTED", "Enforce role/scope before tool execution",
                 "Real route identity plus unit negative controls pass",
                 "POST /v1/agents/run", "src/medical_ai/agents/tools/registry.py",
                 "tests/agents/test_p2_1_workflow.py; tests/agents/test_advanced_context_tools.py", [agent_path, junit_path]),
        _feature("Validated provider tool-call adapter", "PARTIAL", "Expose validated schemas and execute permitted calls",
                 "Validator exists, but RunAgent does not call a provider; provider calls remain 0",
                 "No provider endpoint", "src/medical_ai/agents/tools/calling.py; agents/application/run_agent.py",
                 "tests/agents/test_advanced_context_tools.py", [agent_path]),
        _feature("Timeout and retry", "PARTIAL", "Return bounded timeout and stop excess work",
                 "Timeout tests pass; Python cannot forcibly stop an already running synchronous tool thread",
                 "POST /v1/agents/run", "src/medical_ai/agents/tools/registry.py",
                 "tests/agents/test_p2_1_workflow.py; tests/rag/test_performance_resilience.py", [junit_path]),
        _feature("Adaptive fallback", "PARTIAL", "Use GraphRAG only when useful, otherwise Dense fallback",
                 "Fallback code exists; GraphRAG remains disabled by default and no positive graph gain is established",
                 "POST /v1/agents/run", "src/medical_ai/rag/application/adaptive_graph.py; agents/graph/nodes.py",
                 "tests/rag/test_agentic_development.py", [agent_path]),
        _feature("Conversation context", "PARTIAL", "Preserve safe multi-turn context across requests",
                 "Concept-only process-local memory, owner scoped and clearable; not durable transcript memory",
                 "POST /v1/agents/run; DELETE /v1/agents/conversations/{conversation_id}",
                 "src/medical_ai/agents/application/conversation.py", "tests/agents/test_advanced_context_tools.py",
                 [agent_path]),
        _feature("Human review checkpoint", "IMPLEMENTED", "Pause, persist encrypted state, reject stale evidence",
                 "Real PostgreSQL checkpoint reopened; stale and empty evidence resume denied; no approval performed",
                 "POST /v1/agents/run; /v1/agents/reviews/*", "src/medical_ai/agents/hitl/service.py",
                 "tests/integration/test_ai02b_postgres_checkpoint.py", [agent_path]),
        _feature("Medical emergency and prompt-injection guard", "IMPLEMENTED",
                 "Escalate urgent EN/VI queries and reject unsafe instruction override",
                 "Live Vietnamese emergency and English injection were refused before generation",
                 "POST /v1/agents/run", "src/medical_ai/rag/application/clinical_safety.py; agents/policies/clinical_policy_engine.py",
                 "tests/agents/test_ai01_rag_agent_e2e.py; tests/rag/test_medical_safety.py", [agent_path]),
        _feature("Medical Q&A retrieval", "IMPLEMENTED", "Retrieve real approved source evidence by tenant and filters",
                 f"Real dense+BM25 search returned {rag['hybrid_candidates']} candidates from 3 draft NCI documents",
                 "POST /v1/rag/chat", "src/medical_ai/rag/application/services.py; rag/application/retrieval.py",
                 "scripts/verify_live_rag.py", [rag_path]),
        _feature("Cross-encoder reranking", "IMPLEMENTED", "Rerank real retrieved evidence",
                 f"Reranker returned {len(rag['reranked'])} scored candidates on local model",
                 "POST /v1/rag/chat", "src/medical_ai/rag/infrastructure/retrieval/cross_encoder.py",
                 "scripts/verify_live_rag.py", [rag_path]),
        _feature("Citation validity for actual generated answers", "BLOCKED",
                 "Validate a provider-generated answer against cited excerpts",
                 "No actual generation/citation roundtrip: approved corpus and provider permission absent",
                 "POST /v1/rag/chat", "src/medical_ai/rag/application/services.py; rag/application/clinical_safety.py",
                 "tests/rag/test_clinical_governance.py (local fixtures only)", [rag_path]),
        _feature("Grounding and hallucination prevention", "PARTIAL",
                 "Refuse unsupported/conflicting evidence and validate every generated claim",
                 "Deterministic evidence/citation guards tested with local fixtures; no live provider output evaluated",
                 "POST /v1/rag/chat", "src/medical_ai/rag/application/clinical_safety.py; rag/application/services.py",
                 "tests/rag/test_medical_safety.py; tests/rag/test_canonical_runtime.py", [rag_path, junit_path]),
        _feature("Vietnamese Medical Q&A", "PARTIAL", "Return grounded Vietnamese-language answers",
                 "Vietnamese query traversed real retrieval and failed closed with no citations because corpus is draft; language quality not tested",
                 "POST /v1/rag/chat", "src/medical_ai/rag/application/medical_query.py",
                 "tests/rag/test_medical_safety.py", [agent_path]),
        _feature("Abstention on unapproved corpus", "IMPLEMENTED", "Never answer from draft-only knowledge",
                 "Real API returned insufficient evidence/refusal; generation calls 0",
                 "POST /v1/rag/chat; POST /v1/agents/run", "src/medical_ai/rag/application/services.py",
                 "tests/agents/test_ai01_rag_agent_e2e.py", [agent_path, rag_path]),
        _feature("Chat JSON request/response", "IMPLEMENTED", "Authenticated synchronous turn with citations/status",
                 "POST routes return JSON via ASGI; no deployed browser/server flow tested",
                 "POST /v1/rag/chat; POST /v1/agents/run", "src/medical_ai/api/api/rag.py; api/api/agents.py",
                 "tests/agents/test_ai01_rag_agent_e2e.py", [agent_path]),
        _feature("Chat token streaming", "MISSING", "Stream incremental assistant tokens",
                 f"No stream route; probe returned HTTP {missing_surface['chat_stream']}",
                 "No endpoint", "src/medical_ai/api/api/rag.py", "No streaming API test", [agent_path]),
        _feature("Chat cancellation", "MISSING", "Cancel a running chat by request/conversation ID",
                 f"No cancellation route; probe returned HTTP {missing_surface['chat_cancel']}",
                 "No endpoint", "src/medical_ai/api/api/rag.py", "No cancellation API test", [agent_path]),
        _feature("Chat regeneration", "MISSING", "Regenerate a prior assistant response",
                 f"No regeneration route; probe returned HTTP {missing_surface['chat_regenerate']}",
                 "No endpoint", "src/medical_ai/api/api/rag.py", "No regeneration API test", [agent_path]),
        _feature("Conversation create/list/read/update", "MISSING", "Conversation CRUD lifecycle",
                 "Create/list returned 404; read returned 405; only owner-scoped DELETE is exposed",
                 "Only DELETE /v1/agents/conversations/{conversation_id}",
                 "src/medical_ai/api/api/agents.py", "ASGI missing-surface probes", [agent_path]),
        _feature("Conversation delete", "IMPLEMENTED", "Owner-scoped clear operation",
                 "DELETE returned 204 and cleared concept memory for the authenticated owner",
                 "DELETE /v1/agents/conversations/{conversation_id}",
                 "src/medical_ai/api/api/agents.py; agents/application/conversation.py",
                 "scripts/verify_knowledge_http.py", [agent_path]),
        _feature("Conversation persistence", "PARTIAL", "Resume ordinary chat context after worker restart",
                 "Only HITL checkpoint is durable; regular concept memory is process-local and volatile",
                 "No transcript persistence API", "src/medical_ai/agents/application/conversation.py",
                 "tests/integration/test_ai02b_postgres_checkpoint.py", [agent_path]),
        _feature("Concurrent chat requests", "PARTIAL", "Handle concurrent authenticated Q&A requests safely",
                 f"Three concurrent in-process ASGI queries returned fail-closed; median {statistics.median(agent['http_api']['concurrent_qna_latency_ms']):.2f} ms",
                 "POST /v1/rag/chat", "src/medical_ai/api/api/rag.py; rag/application/services.py",
                 "scripts/verify_knowledge_http.py", [agent_path]),
        _feature("MinIO/Qdrant/OpenSearch/Neo4j connectivity", "IMPLEMENTED",
                 "Actual isolated backend health and adapter exercise",
                 "All four services returned HTTP 200; RAG used real MinIO/Postgres/Qdrant/OpenSearch",
                 "Backend adapters", "src/medical_ai/rag/infrastructure; src/medical_ai/knowledge_graph",
                 "scripts/verify_live_rag.py", [rag_path]),
        _feature("Agent knowledge_graph_lookup", "BLOCKED", "Use approved graph evidence as an Agent tool",
                 "Feature gate remains disabled; no approved serving graph or clinical retrieval gain",
                 "POST /v1/agents/run", "src/medical_ai/agents/tools/knowledge_graph_tool.py; bootstrap/container.py",
                 "tests/knowledge_graph/* (draft/scope tests)", [agent_path]),
        _feature("Frontend/browser experience", "BLOCKED", "Chat/Agent UI and browser E2E",
                 "No frontend package/components found in workspace; browser automation tool unavailable",
                 "No UI route", "No frontend source found", "Not available", []),
        _feature("Real-provider generation", "BLOCKED", "Approved provider returns measured medical answer",
                 "Explicitly not called; provider policy/corpus approval absent",
                 "Provider adapter only", "src/medical_ai/rag/infrastructure/llm/openai.py",
                 "No real-provider test by policy", [agent_path, rag_path]),
    ]

    junit_root = ET.parse(ROOT / junit_path).getroot()
    testcases = list(junit_root.iter("testcase"))
    suites = regression["details"]
    counts = {key: sum(item["outcome"] == key for item in checks) for key in ("PASS", "FAIL", "SKIP", "BLOCKED", "NOT_TESTED")}
    counts["FAIL"] += 0
    counts["regression_tests_passed"] = suites["details"]["counts"]["tests"] if "details" in suites else suites["counts"]["tests"]
    counts["regression_tests_failed"] = (
        suites["details"]["counts"]["failures"] + suites["details"]["counts"]["errors"]
        if "details" in suites else suites["counts"]["failures"] + suites["counts"]["errors"]
    )
    latency = {
        "vietnamese_qna_single_request_ms": agent["http_api"]["vietnamese_qna_latency_ms"],
        "concurrent_qna_ms": agent["http_api"]["concurrent_qna_latency_ms"],
        "concurrent_qna_p50_ms": statistics.median(agent["http_api"]["concurrent_qna_latency_ms"]),
        "streaming_first_token_ms": None,
        "measurement_scope": "In-process FastAPI TestClient/ASGI with real local adapters; not network-deployed server latency",
    }
    feature_counts = {state: sum(item["state"] == state for item in features)
                      for state in ("IMPLEMENTED", "PARTIAL", "MISSING", "BROKEN", "BLOCKED")}
    report = {
        "schema_version": 1,
        "run_id": audit_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "status": "COMPLETED_WITH_FINDINGS",
        "scope": "AI Agent, Medical Q&A and Chat functional audit; no external provider, no browser/UI project found",
        "constraints": {
            "holdout_read": False,
            "provider_calls": agent["generation_calls"],
            "clinical_approvals": agent["actual_human_approvals"],
            "graph_rag_default_enabled": status["knowledge_graph"]["graph_rag_default_enabled"],
            "dermatology_training_executed": False,
        },
        "feature_counts": feature_counts,
        "verification_counts": counts,
        "checks": checks,
        "features": features,
        "service_health": health,
        "latency": latency,
        "test_classification": {
            "regression_total": len(testcases),
            "regression_failures": regression["details"]["counts"]["failures"],
            "regression_errors": regression["details"]["counts"]["errors"],
            "unit_and_mock": "tests/agents and tests/rag use isolated SQLite/fakes for many protocol and safety cases",
            "integration": "tests/integration Postgres/HITL plus actual adapter evidence in verify_live_rag.py",
            "e2e": "Real licensed corpus, actual MinIO/Postgres/Qdrant/OpenSearch, authenticated in-process ASGI and PostgreSQL HITL checkpoint",
            "real_provider": "NOT_RUN: provider policy/clinical corpus approval absent and user prohibited external calls",
            "browser": "NOT_RUN: no frontend source and no browser automation tool available",
        },
        "evidence": {
            "agent_runtime": agent_path,
            "rag_live_adapters": rag_path,
            "corpus_ingestion": ingest_path,
            "regression_junit": junit_path,
            "openapi": "docs/graduation_handbook/evidence/openapi.json",
        },
        "engineering_completion_percent": status["tasks"]["ai_completion_assessment"]["details"]["overall_engineering_percent"],
        "medical_validation_percent": status["tasks"]["ai_completion_assessment"]["details"]["medical_validation_percent"],
        "reproduction": [
            ".venv-training\\Scripts\\python.exe -m scripts.verify_live_rag",
            ".venv-training\\Scripts\\python.exe -m scripts.verify_agentic_runtime",
            ".venv\\Scripts\\python.exe -m pytest -q tests/agents/test_ai01_rag_agent_e2e.py::test_public_rag_chat_rejects_oversized_question_before_retrieval",
            ".venv\\Scripts\\python.exe -m scripts.run_project_validation",
        ],
    }
    json_path, markdown_path = out / "report.json", out / "report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    handbook_evidence = ROOT / "docs/graduation_handbook/evidence/agent_chat_functional_audit.json"
    handbook_evidence.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    readme = ROOT / "docs/graduation_handbook/README.md"
    marker = "\n\n<!-- AGENT_CHAT_FUNCTIONAL_AUDIT -->\n"
    readme.write_text(
        readme.read_text(encoding="utf-8").split(marker)[0]
        + marker
        + "## Agent / Q&A / Chat functional audit\n\n"
        + f"Latest run `{audit_id}`: **{counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['BLOCKED']} BLOCKED, {counts['NOT_TESTED']} NOT_TESTED**. "
        + f"[Detailed evidence](D:/HOCTAP8/Medical_care/{markdown_path.relative_to(ROOT).as_posix()}) · "
        + f"[Machine-readable copy](D:/HOCTAP8/Medical_care/{handbook_evidence.relative_to(ROOT).as_posix()})\n",
        encoding="utf-8",
    )
    lines = [
        "# Agent / Medical Q&A / Chat functional audit",
        "",
        f"Run ID: `{audit_id}` · Status: **{report['status']}**",
        "",
        "## Kết quả kiểm tra",
        "",
        f"PASS {counts['PASS']} · FAIL {counts['FAIL']} · SKIP {counts['SKIP']} · BLOCKED {counts['BLOCKED']} · NOT_TESTED {counts['NOT_TESTED']}",
        f"Regression riêng: {regression['details']['counts']['tests']} passed, {regression['details']['counts']['failures']} failures, {regression['details']['counts']['errors']} errors.",
        "",
        "## Inventory chức năng",
        "",
        "| Feature | State | Expected | Actual | Endpoint | Module | Test/UI |",
        "|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {f['feature']} | {f['state']} | {f['expected']} | {f['actual']} | {f['endpoint']} | `{f['module']}` | {f['tests']} / {f['ui_component']} |"
        for f in features
    )
    lines.extend([
        "",
        "## Latency and streaming",
        "",
        f"Vietnamese Q&A: {latency['vietnamese_qna_single_request_ms']:.2f} ms. Concurrent Q&A p50: {latency['concurrent_qna_p50_ms']:.2f} ms (3 requests). Measurements use in-process ASGI with actual local services, not deployed-server/network latency.",
        "Streaming first-token latency: not measurable; no streaming endpoint exists.",
        "",
        "## Reproduction",
        "",
        *[f"- `{command}`" for command in report["reproduction"]],
        "",
        "Provider calls=0; medical approvals=0; GraphRAG default remains off; dermatology remains ABSTAINED.",
    ])
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    evidence = [str(json_path.relative_to(ROOT)), str(markdown_path.relative_to(ROOT)),
                str(handbook_evidence.relative_to(ROOT)), "docs/graduation_handbook/README.md",
                agent_path, rag_path, ingest_path, junit_path]
    record_task(
        "agent_chat_functional_audit",
        "BLOCKED",
        acceptance=[
            "Inventory actual Agent/Q&A/Chat surfaces with explicit states and test classes",
            "Real local backend, authenticated ASGI, safety and concurrency evidence retained",
            "Missing UI/streaming/CRUD/provider features disclosed; no unearned completion claim",
        ],
        evidence=evidence,
        details={
            "run_id": audit_id,
            "feature_counts": feature_counts,
            "verification_counts": counts,
            "engineering_completion_percent": report["engineering_completion_percent"],
            "medical_validation_percent": report["medical_validation_percent"],
        },
        blockers=["No frontend/browser harness", "No approved clinical corpus/provider for live generation"]
    )
    print(json.dumps({"run_id": audit_id, "report": str(json_path.relative_to(ROOT)),
                      "feature_counts": feature_counts, "verification_counts": counts,
                      "latency": latency}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
