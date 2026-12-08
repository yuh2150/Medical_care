"""Collect hashes of actual artifacts and execution receipts; no new readiness claims."""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import requests

from medical_ai.ml.reliability.dataset_audit import file_sha256
from medical_ai.rag.domain.knowledge import KnowledgeSource
from medical_ai.rag.infrastructure.sources import verify_publisher_policy
from scripts.project_status import ROOT, STATUS_PATH, record_task
from scripts.run_project_validation import CHANGED


def main() -> None:
    state = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    running = [key for key, task in state["tasks"].items() if task["status"] == "IN_PROGRESS"]
    if running:
        raise RuntimeError("Tasks are still running: " + ", ".join(running))
    output = ROOT / "artifacts/evidence/final"
    output.mkdir(parents=True, exist_ok=True)
    evidence = sorted(
        {
            str(Path(path).as_posix())
            for key, task in state["tasks"].items()
            if key != "evidence_bundle"
            for path in task["evidence"]
        }
    )
    knowledge_path = ROOT / "artifacts/knowledge/v2/manifest.json"
    knowledge_integrity = None
    if knowledge_path.exists():
        manifest = json.loads(knowledge_path.read_text(encoding="utf-8"))
        specs = {
            item["source_id"]: KnowledgeSource(**item)
            for item in json.loads((ROOT / "configs/knowledge_sources.json").read_text(encoding="utf-8"))["sources"]
        }
        retained = set(evidence)
        for row in manifest["records"]:
            source = specs[row["source_id"]]
            if not source.permits_ingestion(research_only=manifest["research_only"]):
                raise RuntimeError("Corpus rights or purpose verification failed")
            if row["approval_status"] != "draft" or row["clinical_review_status"] != "PENDING_REVIEW":
                raise RuntimeError("Collector must not simulate clinical approval")
            policy_path = Path(row["raw_path"]).parent / "license_evidence.html"
            for path, digest in (
                (Path(row["raw_path"]), row["raw_sha256"]),
                (Path(row["text_path"]), row["text_sha256"]),
                (policy_path, row["policy_sha256"]),
            ):
                if file_sha256(ROOT / path) != digest:
                    raise RuntimeError(f"Corpus evidence integrity mismatch: {row['source_id']}")
                retained.add(path.as_posix())
            verify_publisher_policy(source, (ROOT / policy_path).read_bytes(), row)
        evidence = sorted(retained)
        knowledge_integrity = {
            "documents": len(manifest["records"]),
            "publishers": sorted({row["publisher"] for row in manifest["records"]}),
            "languages": sorted({row["language"] for row in manifest["records"]}),
            "raw_text_and_policy_hashes_verified": True,
            "publisher_policy_notices_rechecked": True,
            "all_documents_draft_pending_review": True,
        }
    handbook = ROOT / "docs/graduation_handbook"
    if handbook.exists():
        evidence = sorted(
            {
                *evidence,
                *[
                    p.relative_to(ROOT).as_posix()
                    for p in handbook.rglob("*")
                    if p.is_file() and p.suffix in {".md", ".json"}
                ],
            }
        )
    files = [
        {"path": path, "bytes": (ROOT / path).stat().st_size, "sha256": file_sha256(ROOT / path)} for path in evidence
    ]
    sources = sorted(
        {
            *CHANGED,
            "scripts/finalize_ai_evidence.py",
            "configs/skin_v2_acceptance.json",
            "contracts/medical_core_ai_v1.json",
            "infrastructure/compose/ai.integration.yaml",
            "infrastructure/compose/knowledge-graph.integration.yaml",
            "configs/knowledge_graph/schema.json",
            "configs/knowledge_graph/ontology_registry.json",
            "configs/knowledge_graph_backlog.json",
            "src/medical_ai/platform/persistence/versions/0008_medical_knowledge_graph.sql",
            "pyproject.toml",
            "uv.lock",
            "docs/knowledge-graph-execution.md",
            "src/medical_ai/ml/components/model_trainer.py",
            "configs/knowledge_sources.json",
            "configs/ai_execution_scope.json",
            "configs/retrieval_benchmark_v2.json",
            "configs/retrieval_benchmark_fresh_v3.json",
            "docs/knowledge-graph-development-v2.md",
            "configs/retrieval_selected.json",
            "docs/knowledge-execution.md",
            ".env.example",
            "src/medical_ai/rag/infrastructure/retrieval/qdrant_index.py",
        }
    )
    fingerprint = [{"path": path, "sha256": file_sha256(ROOT / path)} for path in sources]
    health = {}
    for name, endpoint in {
        "minio": "http://127.0.0.1:58000/minio/health/live",
        "qdrant": "http://127.0.0.1:56333/readyz",
        "opensearch": "http://127.0.0.1:58001/_cluster/health",
        "neo4j": "http://127.0.0.1:57474/",
    }.items():
        response = requests.get(endpoint, timeout=5)
        response.raise_for_status()
        health[name] = {"http_status": response.status_code}
    docker = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            "{{.Name}} {{.Image}}",
            *[f"medicalcare-ai-integration-{name}-1" for name in ("postgres", "minio", "qdrant", "opensearch")],
            "medicalcare-kg-integration-neo4j-1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "files": files,
        "source_fingerprints": fingerprint,
        "docker_image_ids": docker.stdout.splitlines(),
        "service_health": health,
        "knowledge_integrity": knowledge_integrity,
        "clinical_or_production_approval_claimed": False,
        "remaining_blockers": {
            key: task["blockers"] for key, task in state["tasks"].items() if task["status"] == "BLOCKED"
        },
        "backlog_mapping": state["backlog_mapping"],
    }
    target = output / "evidence_manifest.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    record_task(
        "evidence_bundle",
        "COMPLETED",
        acceptance=[
            "Every referenced artifact exists and is hashed",
            "Source fingerprints and actual Docker image identities retained",
            "Blockers preserved",
        ],
        evidence=[str(target.relative_to(ROOT))],
        details={"artifact_files": len(files), "source_files": len(fingerprint)},
    )
    print(json.dumps({"artifact_files": len(files), "source_files": len(fingerprint), "health": health}), flush=True)


if __name__ == "__main__":
    main()
