"""Transparent evidence-based engineering rubric, not a clinical readiness certificate or file-count metric."""

import json
from datetime import UTC, datetime

from scripts.build_graduation_inventory import ROOT, link
from scripts.project_status import record_task
from scripts.render_graduation_appendices import append, table


def main():
    state = json.loads((ROOT / "AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    kg = state["knowledge_graph"]
    contextual = (
        json.loads((ROOT / kg["contextual_relation_classifier"]).read_text())
        if kg.get("contextual_relation_classifier")
        else None
    )
    weights = {
        "Skin ML": 0.15,
        "Knowledge Base": 0.15,
        "RAG": 0.15,
        "Knowledge Graph": 0.15,
        "AI Agent": 0.15,
        "Platform/Safety": 0.10,
        "AI Service Integration": 0.10,
        "Documentation": 0.05,
    }
    rows = []

    def add(module, feature, expected, actual, i, r, e, source, evidence, remaining):
        # These are disclosed assessment judgments anchored to concrete acceptance scope,
        # not measured probabilities. No test/file counts enter this formula.
        score = 100 * (0.4 * i + 0.3 * r + 0.3 * e)
        rows.append(
            {
                "module": module,
                "sub_feature": feature,
                "expected": expected,
                "actual": actual,
                "implementation": i,
                "runtime": r,
                "evaluation": e,
                "completion_percent": round(score, 2),
                "status": "COMPLETED_IN_STATED_SCOPE" if (i, r, e) == (1, 1, 1) else "PARTIAL_OR_BLOCKED",
                "source": source,
                "evidence": evidence,
                "remaining_work": remaining,
            }
        )

    task_evidence = lambda task: state["tasks"][task]["evidence"][0]
    add(
        "Skin ML",
        "Lesion group split",
        "All images assigned; lesion/image/hash overlap0",
        "8023/995/997; complete audited manifests",
        1,
        1,
        1,
        "src/medical_ai/ml/reliability/splits.py",
        task_evidence("skin_dataset"),
        "Patient/site/pretraining overlap not proven; keep protocol",
    )
    add(
        "Skin ML",
        "SCIN EfficientNet-B0 training/inference",
        "Fresh checkpoint + independent target quality",
        "new checkpoint runs, quality gate fails",
        1,
        0.75,
        0.5,
        "src/medical_ai/ml/infrastructure/local_skin.py",
        task_evidence("skin_training_standard20"),
        "Suspended training; accuracy/F1/latency gates unmet",
    )
    add(
        "Skin ML",
        "Calibration/XAI",
        "Bound artifacts, real gradients, acceptable calibration",
        "Grad-CAM actual, ECE exceeds gate",
        1,
        0.75,
        0.5,
        "src/medical_ai/ml/reliability/calibration.py",
        task_evidence("skin_inference_gradcam"),
        "Calibration/generalization quality and independent clinical assessment",
    )
    add(
        "Skin ML",
        "OOD/clinical release",
        "All required OOD scopes and release criteria",
        "digit-only weak detector; ABSTAINED",
        0.75,
        0.75,
        0,
        "src/medical_ai/ml/reliability/policy.py",
        task_evidence("skin_ood"),
        "External smartphone/corrupted/unsupported scope validation; no release",
    )
    add(
        "Knowledge Base",
        "Rights-gated ingestion/index",
        "Permitted actual sources + exact scoped storage agreement",
        "42draft docs/447chunks/5-store receipts",
        1,
        1,
        1,
        "scripts/synchronize_medical_knowledge.py",
        kg["latest_synchronization"],
        "Engineering scope complete; clinical approval separate",
    )
    add(
        "Knowledge Base",
        "Parsing/OCR/semantic chunks",
        "Offsets/quality/dedup and representative document evaluation",
        "actual clean-page OCR; semantic indexing",
        1,
        0.75,
        0.25,
        "src/medical_ai/rag/application/semantic_chunking.py",
        task_evidence("kb_actual_ocr"),
        "Independent multi-page/noisy/VI layout benchmark",
    )
    add(
        "Knowledge Base",
        "Bilingual coverage/versioning",
        "Broad reliable specialty/relations coverage",
        "419EN/28VI chunks, immutable versions",
        0.75,
        0.75,
        0.25,
        "scripts/collect_knowledge.py",
        "artifacts/knowledge/v2/manifest.json",
        "Licensed Vietnamese clinical breadth and source adjudication",
    )
    add(
        "Knowledge Base",
        "Clinical review lifecycle",
        "Genuine approved/revoked source acceptance",
        "technical workflow/denials,0clinicalapprovals",
        1,
        0.75,
        0,
        "src/medical_ai/rag/application/lifecycle.py",
        task_evidence("rag_live_adapters"),
        "Actual authorized reviewers; no autonomous approval",
    )
    add(
        "RAG",
        "Dense/BM25/hybrid",
        "Scoped retrieval and target clinical qrels",
        "real six-method weak-sourcefinding comparison",
        1,
        1,
        0.5,
        "src/medical_ai/rag/application/retrieval.py",
        kg["fresh_graph_rag_evaluation"],
        "Clinical/exhaustive relevance judgments and broader unseen queries",
    )
    add(
        "RAG",
        "Reranking/context",
        "Dev-only selection; validated evidence context",
        "actual CE and quota experiments; distribution dependent",
        1,
        1,
        0.5,
        "src/medical_ai/rag/infrastructure/retrieval/cross_encoder.py",
        kg["fresh_graph_rag_evaluation"],
        "Broader dev ablations without reusing final holdout",
    )
    add(
        "RAG",
        "Adaptive/Agentic retrieval",
        "Bounded rewrite/retry/clarify/fallback; measured task gains",
        "protocols/traces, preserved Dense; no incremental clinical gain",
        1,
        0.75,
        0.25,
        "src/medical_ai/rag/application/adaptive_graph.py",
        kg["fresh_graph_rag_evaluation"],
        "Independent multi-hop sufficiency/task-success benchmark",
    )
    add(
        "RAG",
        "Generation/citation",
        "Permitted real outputs + faithfulness/citation/correctness",
        "provider/source gates block clinical generation",
        1,
        0.5,
        0,
        "src/medical_ai/rag/application/services.py",
        task_evidence("rag_clinical_generation_evaluation"),
        "Approved corpus/provider and reviewed answer labels",
    )
    add(
        "RAG",
        "Medical claims/document QA",
        "Grounded claim and document acceptance",
        "annotation-based failclosed verification; limited OCR",
        1,
        0.5,
        0.25,
        "src/medical_ai/claims/application/verification.py",
        "benchmarks/ai04_claim_verification_v1.json",
        "Independent medical claim/OCR/table evaluation; no NLI claim",
    )
    add(
        "Knowledge Graph",
        "Graph schema",
        "7types/5predicates/strict provenance invariants",
        "schema/validation executed",
        1,
        1,
        1,
        "src/medical_ai/knowledge_graph/domain/models.py",
        task_evidence("KG-001"),
        "New semantic mappings require review separately",
    )
    add(
        "Knowledge Graph",
        "Medical NER",
        "Macro7type>=.85, pertype/language>=.75",
        "English family F1 .8212, VI unvalidated",
        1,
        1,
        0.5,
        "src/medical_ai/knowledge_graph/infrastructure/biomedical_ner.py",
        kg["fresh_medical_holdout"],
        "Seven-type EN/VI annotations/quality; new unseen evaluation",
    )
    add(
        "Knowledge Graph",
        "Contextual linking",
        "Accuracy@1>=.90 + NIL/coverage",
        "supported oracle .5624, acceptedprecision .9583",
        1,
        1,
        0.5,
        "src/medical_ai/knowledge_graph/application/semantic_linking.py",
        kg["fresh_medical_holdout"],
        "Candidate recall/type ambiguity and reviewed aliases; no forced links",
    )
    add(
        "Knowledge Graph",
        "Relation extraction",
        "Canonicalprecision>=.95/contra>=.98 independent gold",
        (
            f"nativeheldF1 .1216 historical; contextual DEV F1 {contextual['selected']['f1']:.4f}/precision {contextual['selected']['precision']:.4f}, not promoted"
            if contextual
            else "nativeheldF1 .1216; encoderdev .0952 not promoted"
        ),
        0.75,
        0.75,
        0.25,
        "src/medical_ai/knowledge_graph/application/relations.py",
        kg.get("contextual_relation_classifier", kg["relation_encoder_development"]),
        "Document evidence model, canonical five-predicate gold, new held",
    )
    add(
        "Knowledge Graph",
        "Authority/projection/lifecycle",
        "Exact scoped graph + lag/retry/review acceptance",
        "PG/Neo4j actual70assertions and negative lifecycle",
        1,
        1,
        0.5,
        "src/medical_ai/knowledge_graph/infrastructure/postgres.py",
        task_evidence("KG-008"),
        "Genuine approved serving lifecycle and long-running operations",
    )
    add(
        "Knowledge Graph",
        "Graph retrieval/GraphRAG",
        "Multi-hop gain>=.03 Recall@5, bounded singlehop loss",
        "no graph gain over matchedhybrid; weight0/defaultoff",
        1,
        0.75,
        0.25,
        "src/medical_ai/rag/application/graph_retrieval.py",
        kg["fresh_graph_rag_evaluation"],
        "Independent clinical multi-hop paths/qrels and efficacy",
    )
    add(
        "Knowledge Graph",
        "Medical graph validation",
        "Qualified source/assertion/alias approval",
        "all unapproved; structural integrity only",
        0.5,
        0.5,
        0,
        "src/medical_ai/knowledge_graph/application/governance.py",
        task_evidence("KG-007"),
        "Independent authorized clinical review; cannot substitute synthetic approval",
    )
    add(
        "AI Agent",
        "Supervisor/tools",
        "Bounded authorized orchestration, independent clinical routing",
        "deterministic LangGraph and actualdenial paths",
        1,
        0.75,
        0.25,
        "src/medical_ai/agents/graph/clinical_graph.py",
        task_evidence("agentic_canonical_runtime"),
        "Broad labelled intent/tool/task evaluation",
    )
    add(
        "AI Agent",
        "Memory/context",
        "Owner-scoped context and verified multi-turn task quality",
        "conceptmemory/erase/ASGI checks",
        1,
        0.75,
        0.25,
        "src/medical_ai/agents/application/conversation.py",
        task_evidence("agent_authenticated_multiturn_api"),
        "Long-horizon/clinical memory quality and persistence acceptance",
    )
    add(
        "AI Agent",
        "HITL",
        "Encrypted resumable current-evidence review",
        "actualPGcheckpoint reopen and invalidrevision denial",
        1,
        0.75,
        0.25,
        "src/medical_ai/agents/hitl/service.py",
        task_evidence("agentic_canonical_runtime"),
        "Positive authorized clinical review workflow",
    )
    add(
        "AI Agent",
        "Patient/appointment tools",
        "Purpose/owner-bound liveCore tasks",
        "synthetic adapters/proposals/HTTP contracts",
        0.75,
        0.5,
        0.25,
        "src/medical_ai/agents/tools/booking_tools.py",
        "benchmarks/ai08_patient_booking_v1.json",
        "LiveCore endpoint/tokens/atomicconfirmation dependencies",
    )
    add(
        "AI Agent",
        "Provider-generated planning",
        "Allowed real model tool calls and measured tasks",
        "validated schema executor; providerplanning unmeasured",
        0.5,
        0.25,
        0,
        "src/medical_ai/agents/tools/calling.py",
        task_evidence("agent_live_provider_planning"),
        "Provider permission and clinical task gold",
    )
    add(
        "Platform/Safety",
        "Auth/tenant/evidence",
        "Correct scoped permissions/revisions/negative cases",
        "JWT/ownership/backend denial evidence",
        1,
        1,
        0.75,
        "src/medical_ai/api/dependencies/auth.py",
        task_evidence("agent_authenticated_multiturn_api"),
        "Independent security review and representative threat testing",
    )
    add(
        "Platform/Safety",
        "Regression/safety protocol",
        "Full prior tests,10actualintegration,20gate,lint",
        "actual validation receipt",
        1,
        1,
        1,
        "scripts/run_project_validation.py",
        task_evidence("full_regression"),
        "Complete in stated engineering suite; not clinical validation",
    )
    add(
        "Platform/Safety",
        "Operations/deployment",
        "Production queues/backup/restore/monitoring/rollout",
        "Actual isolated DVC cache/rebuild and concurrent PG/Neo4j verified; live queues/cluster/long-run acceptance missing"
        if kg.get("dvc_reproduction")
        else "templates and limitedlocal tests",
        0.75,
        0.5,
        0.25,
        "infrastructure/helm/medicalcare-mlops/values.yaml",
        "infrastructure/compose/ai.integration.yaml",
        "Livebroker/cluster/load/backup/security operating acceptance",
    )
    add(
        "AI Service Integration",
        "Canonical AI HTTP",
        "Typed APIs and current real-adapter positive/negative flows",
        "50schema operations; scoped ASGIevidence",
        1,
        0.75,
        0.5,
        "src/medical_ai/api/app.py",
        "docs/graduation_handbook/evidence/openapi.json",
        "Verify every positive operation under intended dependency/policy",
    )
    add(
        "AI Service Integration",
        "MedicalCore confirmation",
        "Verified remote capabilities+atomicbooking",
        "AI strict contract/15offline HTTP cases",
        0.75,
        0.5,
        0.25,
        "src/medical_ai/bookings/core_adapter.py",
        "contracts/medical_core_ai_v1.json",
        "RemoteCore service/token/capability/liveconfirmation",
    )
    add(
        "AI Service Integration",
        "Provider boundary",
        "Authorized real grounded generation",
        "blocked default/no clinical generation outputs",
        1,
        0.25,
        0,
        "src/medical_ai/rag/application/provider_policy.py",
        task_evidence("rag_generation_citation_release"),
        "Approved sources/provider/outbound privacy acceptance",
    )
    add(
        "Documentation",
        "Technical handbook",
        "Source-grounded26chapters/inventories/156QA/reproguide",
        "detailed draft + structural/API/test catalogs",
        1,
        0.75,
        0.5,
        "docs/graduation_handbook/README.md",
        "docs/graduation_handbook/evidence/repository_inventory.json",
        "Independent academic review and all environment-specific command variants",
    )

    modules = {
        name: {
            "weight": weight,
            "score": round(
                sum(r["completion_percent"] for r in rows if r["module"] == name)
                / sum(r["module"] == name for r in rows),
                3,
            ),
        }
        for name, weight in weights.items()
    }
    overall = sum(v["weight"] * v["score"] for v in modules.values())
    dimensions = {}

    def dim(name, atoms):
        dimensions[name] = {
            "score_percent": round(100 * sum(a[1] for a in atoms) / len(atoms), 3),
            "criteria": [{"acceptance": a[0], "credit": a[1], "evidence_or_blocker": a[2]} for a in atoms],
        }

    for name, key in (("Implementation Completion", "implementation"), ("Runtime Verification", "runtime")):
        dimensions[name] = {
            "score_percent": round(
                100
                * sum(
                    weights[m] * sum(r[key] for r in rows if r["module"] == m) / sum(r["module"] == m for r in rows)
                    for m in weights
                ),
                3,
            ),
            "method": f"Same module weights; mean per-feature {key} judgments, see complete rows",
        }
    dim(
        "Data Readiness",
        [
            ("permitted corpus receipts", 1, kg["latest_synchronization"]),
            ("lesion split integrity", 1, task_evidence("skin_dataset")),
            ("public independent English labels", 1, kg["fresh_medical_holdout"]),
            ("licensed reviewed seven-type Vietnamese gold", 0, "missing/licenceblocked"),
            ("independent clinical relation/multi-hop QA", 0, "missing"),
            ("complete external OOD scopes", 0, "digit-only insufficient"),
        ],
    )
    dim(
        "Model Readiness",
        [
            ("checkpoint compatibility/provenance", 1, kg["fresh_medical_holdout"]),
            ("NER seven-type gates", 0, "unmet"),
            ("linking accuracy>=.90", 0, ".5624"),
            ("canonical clinical relation precision", 0, "unvalidated/low native scores"),
            ("skin release", 0, "gatefail"),
            ("OOD release", 0, "unmet"),
        ],
    )
    dim(
        "Knowledge Base Readiness",
        [
            ("ingestion/current counts", 1, kg["latest_synchronization"]),
            ("rights/provenance", 1, "corpusmanifest"),
            ("versioning/authority", 1, "lifecycle tests"),
            ("target bilingual coverage", 0.25, "28VIchunks; narrowcoverage"),
            ("genuine medical approvals", 0, "all42draft"),
        ],
    )
    dim(
        "RAG Readiness",
        [
            ("real dense retrieval", 1, kg["fresh_graph_rag_evaluation"]),
            ("hybrid/rerank weakqrels", 0.5, kg["fresh_graph_rag_evaluation"]),
            ("adaptive clinical evidence sufficiency", 0.25, "protocol only"),
            ("permitted generation", 0, "provider/sourceblocked"),
            ("faithfulness/correctness/citation gold", 0, "missing"),
        ],
    )
    dim(
        "Knowledge Graph Readiness",
        [
            ("schema", 1, "KG-001"),
            ("storage/projection", 1, "KG-008"),
            ("NERtargetgates", 0, "unmet"),
            ("linkinggate", 0, "unmet"),
            ("canonical relationgate", 0, "unmet"),
            ("multi-hop promotiongain", 0, "notdemonstrated"),
            ("approvedgraph", 0, "missing"),
        ],
    )
    dim(
        "AI Agent Readiness",
        [
            ("stateflow/permissions", 1, "LangGraph tests"),
            ("toolvalidation/budgets", 1, "calling/registrytests"),
            ("memoryclinicalquality", 0.5, "scopedprotocols"),
            ("positiveclinicalHITL", 0.25, "negative/reopen verified"),
            ("Corelivetasks", 0, "missingdependency"),
            ("LLMplanning", 0, "unmeasured"),
            ("clinicaltasksuccess", 0, "missinggold"),
        ],
    )
    dim(
        "Testing Completion",
        [
            ("prior full regression", 1, task_evidence("full_regression")),
            ("actualintegration", 1, task_evidence("full_regression")),
            ("safety20", 1, task_evidence("safety_gate")),
            ("scopedlint", 1, task_evidence("scoped_lint")),
            ("independentmodelqualityprotocols", 0.5, kg["fresh_medical_holdout"]),
            ("long-running load/operating", 0, "missing"),
            ("liveCorepositive", 0, "missing"),
            ("clinicalgenerationpositive", 0, "blocked"),
        ],
    )
    dim(
        "Research Completion",
        [
            ("freeze/splits", 1, "publicmanifests"),
            ("publicheldmetrics", 1, kg["fresh_medical_holdout"]),
            ("clusteredCI", 1, kg["fresh_medical_uncertainty"]),
            ("matchedretrievalcontrols", 0.75, kg["fresh_graph_rag_evaluation"]),
            ("clinicalmulti-hopgold", 0, "missing"),
            ("generationevaluation", 0, "blocked"),
            ("newREindependentheld", 0, "notavailable"),
        ],
    )
    dim(
        "Medical Validation Readiness",
        [
            ("genuinecorpusreview", 0, "0approvals"),
            ("assertionreview", 0, "0approvals"),
            ("clinicalaliasreview", 0, "missing"),
            ("prospectiveclinicalacceptance", 0, "notperformed"),
            ("approvedclinicalrelease", 0, "notperformed"),
        ],
    )
    dim(
        "Documentation Completion",
        [
            ("detailed26topics", 1, "handbook"),
            ("source/symbolinventory", 1, "repository_inventory"),
            ("API/testcatalogs", 1, "appendices"),
            ("156defenseanswers", 1, "chapter23"),
            ("allrunbookvariantsverified", 0.5, "onlyselectedcommands/receipts"),
            ("independentacademicreview", 0, "pending"),
        ],
    )
    dim(
        "AI Service Integration Readiness",
        [
            ("AIcontracts", 1, "OpenAPI"),
            ("authenticatedASGIpaths", 0.75, "recordedevidence"),
            ("modelartifactbinding", 1, "newcheckpointAPI"),
            ("Corelive", 0, "missing"),
            ("providerclinicalpositive", 0, "blocked"),
            ("productionrollout", 0, "notverified"),
        ],
    )
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "assessment_type": "Disclosed engineering judgments; not an empirical clinical completion metric",
        "formula": "feature=100*(0.4*I+0.3*R+0.3*E); module=mean(features); overall=sum(module_weight*module)",
        "weights": weights,
        "features": rows,
        "modules": modules,
        "dimensions": dimensions,
        "overall_percent": round(overall, 3),
        "no_file_or_test_count_scoring": True,
        "clinical_release_eligible": False,
        "graph_rag_default_enabled": False,
        "medical_approvals": 0,
        "independent_assessor_reviewed": False,
    }
    path = ROOT / "docs/graduation_handbook/evidence/completion_assessment.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    append(
        "25_FINAL_AI_PROJECT_STATUS.md",
        "## Overall AI/ML Completion\n\n**"
        + str(round(overall, 2))
        + "% theo rubric engineering**, khÃƒÂ´ng phÃ¡ÂºÂ£i clinical release readiness.\n\n"
        + table(
            ["Module", "Weight", "Score"],
            [[k, f"{v['weight'] * 100:.0f}%", f"{v['score']:.2f}%"] for k, v in modules.items()],
        )
        + "\n\n## CÃƒÂ¡c dimensions khÃƒÂ´ng cÃ¡Â»â„¢ng lÃ¡ÂºÂ·p vÃƒÂ o Overall\n\n"
        + table(
            ["Dimension", "Score", "CÃƒÂ¡ch kiÃ¡Â»Æ’m tra"],
            [
                [k, f"{v['score_percent']:.2f}%", "Acceptance atoms/evidence trong completion_assessment.json"]
                for k, v in dimensions.items()
            ],
        )
        + "\n\n## BÃ¡ÂºÂ£ng acceptance tÃ¡Â»Â«ng sub-feature\n\n"
        + table(
            [
                "Module",
                "Sub-feature",
                "Expected",
                "Actual",
                "Implementation",
                "Runtime",
                "Evaluation",
                "Status",
                "Completion %",
                "Evidence",
                "Remaining Work",
            ],
            [
                [
                    r["module"],
                    r["sub_feature"],
                    r["expected"],
                    r["actual"],
                    r["implementation"],
                    r["runtime"],
                    r["evaluation"],
                    r["status"],
                    r["completion_percent"],
                    link(r["source"]) + "; " + link(r["evidence"]),
                    r["remaining_work"],
                ]
                for r in rows
            ],
        )
        + "\n\nCÃƒÂ¡c atom0,25/0,5/0,75 lÃƒÂ  partial credit cÃƒÂ³ giÃ¡ÂºÂ£i thÃƒÂ­ch, khÃƒÂ´ng phÃ¡ÂºÂ£i probability. Medical Validation0% giÃ¡Â»Â¯ Ã„â€˜Ã¡Â»â„¢c lÃ¡ÂºÂ­p dÃƒÂ¹ engineeringcompletion cao hÃ†Â¡n. Evidence cÃƒÂ³ thÃ¡Â»Æ’ lÃƒÂ  lÃ¡Â»â€¹ch sÃ¡Â»Â­; lateststatus/receipt phÃ¡ÂºÂ£i Ã„â€˜Ã†Â°Ã¡Â»Â£c kiÃ¡Â»Æ’m tra trÃ†Â°Ã¡Â»â€ºc demo.",
    )
    record_task(
        "ai_completion_assessment",
        "COMPLETED",
        acceptance=[
            "Explicit acceptance-scoped feature rubric and fixed weights",
            "No file/test count percentages",
            "Readiness and clinical blockers separated",
        ],
        evidence=[str(path.relative_to(ROOT)), "docs/graduation_handbook/25_FINAL_AI_PROJECT_STATUS.md"],
        details={
            "overall_engineering_percent": round(overall, 3),
            "medical_validation_percent": 0,
            "independent_reviewed": False,
        },
    )
    print(
        json.dumps(
            {"overall_percent": round(overall, 3), "dimensions": {k: v["score_percent"] for k, v in dimensions.items()}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
