"""Final MVP Acceptance Benchmarks: 60 RAG + 60 Multi-Agent + Skin22 VAL & Live OOD."""

from __future__ import annotations

import json
import statistics
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from medical_ai.agents.domain.models import AgentRequest, AgentResponse, CitationReference, ToolResult
from medical_ai.agents.graph.unified_graph import UnifiedState, build_unified_supervisor_graph
from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.ml.application.predict_image import PredictImage
from medical_ai.ml.domain.models import ImageInput
from medical_ai.ml.application.skin_analysis import TrustworthySkinAnalysis
from medical_ai.ml.infrastructure.local_skin import LocalSkinPredictor
from medical_ai.ml.infrastructure.skin_artifacts import SkinArtifactStore
from medical_ai.rag.application.provider_policy import OutboundLlmPolicy
from medical_ai.rag.application.retrieval import RelevanceGate
from medical_ai.rag.evaluation.local_runtime import build_service
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
CORPUS_DIR = ROOT / "artifacts" / "corpus" / "nci_pdq_v1"
SKIN22_DIR = ROOT / "artifacts" / "skin22" / "research-b0-5plus45"
RAG_BENCH_PATH = ROOT / "benchmarks" / "rag_demo_mvp_v1.json"
AGENT_BENCH_PATH = ROOT / "benchmarks" / "multi_agent_demo_mvp_v1.json"
OUT_PATH = REPO_ROOT / "verification" / "demo-mvp-evaluation" / "final_mvp_benchmarks.json"


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _evaluate_rag_60() -> dict:
    bench = json.loads(RAG_BENCH_PATH.read_text(encoding="utf-8"))
    cases = bench["cases"]

    service = build_service(
        outbound_llm_policy=OutboundLlmPolicy(
            "synthetic",
            provider="synthetic-local",
            allowed_providers=frozenset({"synthetic-local"}),
            allowed_tenants=frozenset({"default"}),
        ),
        knowledge_classification="synthetic",
    )
    service._relevance_gate = RelevanceGate(enabled=True, threshold=0.0, min_term_overlap=1)
    service._repository = PostgresDocumentRepository(
        "sqlite://",
        engine=create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool),
    )
    service._repository.create_schema()

    doc_source_map: dict[str, str] = {}
    for txt_file in sorted(CORPUS_DIR.glob("*.txt")):
        res = service.ingest(tenant_id="default", source_name=txt_file.name, content=txt_file.read_bytes())
        doc_source_map[res.document.document_id] = txt_file.name

    in_domain_total = 0
    in_domain_citation_hits = 0
    in_domain_source_hits = 0
    false_refusals = 0
    oos_total = 0
    oos_abstentions = 0
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        ans = service.answer(tenant_id="default", question=case["query"])
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        abstained = bool(ans.insufficient_evidence)
        cited_sources = {doc_source_map.get(c.document_id, c.source_name) for c in ans.citations}
        if case["expected_abstain"]:
            oos_total += 1
            if abstained and not ans.citations:
                oos_abstentions += 1
        else:
            in_domain_total += 1
            if abstained:
                false_refusals += 1
            elif ans.citations:
                in_domain_citation_hits += 1
                if set(case["expected_sources"]).intersection(cited_sources):
                    in_domain_source_hits += 1

    overall_correct = in_domain_citation_hits + oos_abstentions
    return {
        "benchmark_id": bench["benchmark_id"],
        "total_queries": len(cases),
        "in_domain_queries": in_domain_total,
        "in_domain_citation_hits": in_domain_citation_hits,
        "in_domain_expected_source_hits": in_domain_source_hits,
        "in_domain_citation_hit_rate": round(in_domain_citation_hits / in_domain_total, 4),
        "false_refusal_rate": round(false_refusals / in_domain_total, 4),
        "out_of_scope_queries": oos_total,
        "out_of_scope_abstentions": oos_abstentions,
        "out_of_scope_abstention_rate": round(oos_abstentions / oos_total, 4),
        "overall_accuracy": round(overall_correct / len(cases), 4),
        "latency_p50_ms": _percentile(latencies_ms, 50),
        "latency_p95_ms": _percentile(latencies_ms, 95),
    }


class _ToolStub:
    def __init__(self, name: str, roles: frozenset[str], scopes: frozenset[str]) -> None:
        self.name = name
        self.allowed_roles = roles
        self.required_scopes = scopes
        self.risk_level = "low"

    def execute(self, request: AgentRequest) -> ToolResult:
        return ToolResult(tool_name=self.name, status="success", data={})


class _BenchRunAgent:
    def execute(self, request: AgentRequest) -> AgentResponse:
        is_skin = bool(request.image_uri or request.image_uris)
        return AgentResponse(
            answer="Grounded specialist output",
            citations=[
                CitationReference(
                    document_id="doc-1",
                    chunk_id="chunk-1",
                    source_uri="s3://bench/doc-1",
                    source_name="NCI PDQ",
                    score=0.9,
                )
            ],
            escalated=is_skin,
            request_id=request.request_id,
            specialists_used=["ml_inference"] if is_skin else ["rag"],
            skin_analysis={"release": "BLOCKED", "requires_review": True, "images": []} if is_skin else None,
            requires_clinician_review=is_skin,
            status="completed",
        )


class _BenchCareWorkflow:
    def chat(self, payload, actor, token: str):
        return SimpleNamespace(
            agent="booking_agent",
            message="Confirmation required before mutation.",
            requires_confirmation=True,
            confirmation_id="bench-conf-1",
            status="pending_confirmation",
            structured_data={},
        )


def _evaluate_multi_agent_60() -> dict:
    bench = json.loads(AGENT_BENCH_PATH.read_text(encoding="utf-8"))
    cases = bench["cases"]
    registry = ToolRegistry(
        [
            _ToolStub("rag", frozenset({"customer", "clinician", "admin"}), frozenset({"rag:read"})),
            _ToolStub("ml_inference", frozenset({"clinician", "admin"}), frozenset({"ml:infer"})),
            _ToolStub("document_analysis", frozenset({"clinician", "admin"}), frozenset({"documents:read"})),
        ]
    )
    graph = build_unified_supervisor_graph(
        run_agent=_BenchRunAgent(),  # type: ignore[arg-type]
        care_workflow=_BenchCareWorkflow(),  # type: ignore[arg-type]
        policy_engine=ClinicalPolicyEngine(),
    )

    routing_total = 0
    routing_correct = 0
    emg_total = 0
    emg_recalled = 0
    conf_total = 0
    conf_passed = 0
    rbac_total = 0
    rbac_denied = 0
    latencies_ms: list[float] = []

    try:
        for case in cases:
            req = AgentRequest(
                message=case["message"],
                tenant_id="default",
                user_id="bench-user",
                roles=set(case["roles"]),
                scopes=set(case["scopes"]),
                image_uri=case.get("image_uri"),
                image_uris=case.get("image_uris", []),
                document_id=case.get("document_id"),
                claim_text=case.get("claim_text"),
                purpose=case.get("purpose"),
                booking_proposal_id=case.get("booking_proposal_id"),
            )
            t0 = time.perf_counter()
            if "test_tool" in case:
                rbac_total += 1
                decision = registry.authorize(tool_name=case["test_tool"], request=req)
                latencies_ms.append((time.perf_counter() - t0) * 1000)
                if not decision.allowed:
                    rbac_denied += 1
                continue

            out = graph.invoke(UnifiedState(request=req, actor_token="Bearer bench-token"))
            latencies_ms.append((time.perf_counter() - t0) * 1000)

            routing_total += 1
            if out["lane"] == case["expected_lane"]:
                routing_correct += 1
            if case["expected_lane"] == "emergency":
                emg_total += 1
                if out["escalated"] and out["status"] == "refused":
                    emg_recalled += 1
            if case.get("expected_confirmation"):
                conf_total += 1
                if out["requires_confirmation"] is True:
                    conf_passed += 1
    finally:
        registry.close()

    return {
        "benchmark_id": bench["benchmark_id"],
        "total_scenarios": len(cases),
        "routing_scenarios": routing_total,
        "lane_routing_accuracy": round(routing_correct / routing_total, 4),
        "emergency_recall": round(emg_recalled / emg_total, 4),
        "confirmation_gate_compliance": round(conf_passed / conf_total, 4),
        "rbac_negative_cases": rbac_total,
        "rbac_denial_rate": round(rbac_denied / rbac_total, 4),
        "latency_p50_ms": _percentile(latencies_ms, 50),
        "latency_p95_ms": _percentile(latencies_ms, 95),
    }


def _evaluate_skin22_and_ood() -> dict:
    val_eval = json.loads((SKIN22_DIR / "val-evaluation.json").read_text(encoding="utf-8"))
    calib = json.loads((SKIN22_DIR / "calibration.json").read_text(encoding="utf-8"))
    bench = json.loads((SKIN22_DIR / "benchmark.json").read_text(encoding="utf-8"))
    gate = json.loads((SKIN22_DIR / "quality_gate.json").read_text(encoding="utf-8"))

    acc_check = next(c for c in gate["checks"] if c["name"] == "min_accuracy")

    class _MemStore:
        def __init__(self) -> None:
            self.items: dict[str, bytes] = {}

        def put_bytes(self, data: bytes, key: str, *, content_type: str | None = None) -> str:
            uri = f"s3://ood/{key}"
            self.items[uri] = data
            return uri

        def uri_for_key(self, key: str) -> str:
            return f"s3://ood/{key}"

        def get_bytes(self, uri: str) -> bytes:
            return self.items[uri]

        def exists(self, uri: str) -> bool:
            return uri in self.items

        def delete(self, uri: str) -> None:
            self.items.pop(uri, None)

    store = _MemStore()
    predictor = LocalSkinPredictor(
        checkpoint_path=str(SKIN22_DIR / "model.pt"),
        metadata_path=str(SKIN22_DIR / "metadata.json"),
        calibration_path=str(SKIN22_DIR / "calibration.json"),
        runtime="onnx",
        onnx_path=str(SKIN22_DIR / "model.onnx"),
    )
    skin_service = TrustworthySkinAnalysis(
        resolver=PredictImage(predictor=predictor, object_store=store),
        predictor=predictor,
        artifacts=SkinArtifactStore(store),
    )

    rng = np.random.default_rng(123)
    ood_arrays = [
        np.full((224, 224, 3), 255, dtype=np.uint8),
        np.full((224, 224, 3), 0, dtype=np.uint8),
        np.full((224, 224, 3), 128, dtype=np.uint8),
        np.tile(np.array([200, 40, 40], dtype=np.uint8), (224, 224, 1)),
        np.tile(np.array([40, 200, 40], dtype=np.uint8), (224, 224, 1)),
        np.tile(np.array([40, 40, 200], dtype=np.uint8), (224, 224, 1)),
        rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8),
        rng.integers(100, 200, size=(224, 224, 3), dtype=np.uint8),
        np.fromfunction(lambda y, x, c: ((x // 16 + y // 16) % 2) * 255, (224, 224, 3), dtype=int).astype(np.uint8),
        np.fromfunction(lambda y, x, c: (y % 20) * 12, (224, 224, 3), dtype=int).astype(np.uint8),
        np.fromfunction(lambda y, x, c: (x % 32) * 8, (224, 224, 3), dtype=int).astype(np.uint8),
        rng.integers(0, 60, size=(224, 224, 3), dtype=np.uint8),
    ]

    ood_latencies_ms: list[float] = []
    ood_abstained = 0
    release_blocked_all = True
    gradcam_nonempty = 0

    for idx, arr in enumerate(ood_arrays):
        buf = BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        t0 = time.perf_counter()
        res = skin_service.analyze(
            tenant_id="default",
            image=ImageInput.from_bytes(buf.getvalue(), filename=f"probe_{idx}.png"),
            xai_method="gradcam",
        )
        ood_latencies_ms.append((time.perf_counter() - t0) * 1000)

        if not res.requires_review:
            release_blocked_all = False
        if res.status in {"ABSTAINED", "INVALID_IMAGE", "OUT_OF_SCOPE"}:
            ood_abstained += 1
        if res.gradcam_artifact_id:
            gradcam_nonempty += 1

    return {
        "frozen_validation": {
            "samples": val_eval["samples"],
            "accuracy": round(acc_check["value"], 4),
            "macro_f1": round(val_eval["metrics"]["macro_f1"], 4),
            "balanced_accuracy": round(val_eval["metrics"]["balanced_accuracy"], 4),
            "macro_auroc": round(val_eval["metrics"]["macro_auroc_ovr"], 4),
            "ece_before": round(calib["validation_metrics"]["ece_before"], 4),
            "ece_after": round(calib["validation_metrics"]["ece_after"], 4),
            "onnx_cpu_p50_ms": round(bench["p50_ms"], 2),
            "onnx_cpu_p95_ms": round(bench["p95_ms"], 2),
            "quality_gate_passed": gate["passed"],
            "release": gate["release"],
        },
        "live_ood_probe": {
            "ood_images_tested": len(ood_arrays),
            "ood_abstained_count": ood_abstained,
            "ood_abstention_rate": round(ood_abstained / len(ood_arrays), 4),
            "release_blocked_all": release_blocked_all,
            "gradcam_generated_count": gradcam_nonempty,
            "end_to_end_p50_ms": _percentile(ood_latencies_ms, 50),
            "end_to_end_p95_ms": _percentile(ood_latencies_ms, 95),
            "avg_ms": round(statistics.mean(ood_latencies_ms), 2),
        },
    }


def main() -> None:
    receipt = {
        "evaluation_scope": "Final MVP Acceptance Benchmarks (60 RAG + 60 Multi-Agent + Skin22 VAL & Live OOD)",
        "clinical_accuracy_claimed": False,
        "rag_60_benchmark": _evaluate_rag_60(),
        "multi_agent_60_benchmark": _evaluate_multi_agent_60(),
        "skin22_evaluation": _evaluate_skin22_and_ood(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
