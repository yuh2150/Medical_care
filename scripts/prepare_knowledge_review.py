"""Submit real isolated documents for independent review; never approve or invent labels."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_urlsafe
from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from jose import jwt

from medical_ai.api.api.rag import router
from medical_ai.api.dependencies.auth import get_auth_settings
from scripts.knowledge_runtime import attach_runtime
from scripts.project_status import record_task


def main():
    runtime = attach_runtime()
    checkpoint = runtime["checkpoint"]
    tenant = checkpoint["tenant"]
    secret = token_urlsafe(48)
    os.environ.update(
        ENVIRONMENT="local",
        DEV_AUTH_BYPASS="false",
        JWT_SECRET=secret,
        JWT_ISSUER="knowledge-review-test",
        JWT_AUDIENCE="knowledge-review-test",
        JWT_ALG="HS256",
    )
    get_auth_settings.cache_clear()
    token = jwt.encode(
        {
            "sub": "isolated-knowledge-submitter",
            "tenant_id": tenant,
            "roles": ["knowledge_manager"],
            "scope": "rag:submit rag:read",
            "iss": "knowledge-review-test",
            "aud": "knowledge-review-test",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        secret,
        algorithm="HS256",
    )
    headers = {"Authorization": "Bearer " + token}
    app = FastAPI()
    app.state.container = SimpleNamespace(rag_service=runtime["service"])
    app.include_router(router)
    packet, transitions = [], []
    manifest = json.loads(Path("artifacts/knowledge/v2/manifest.json").read_text(encoding="utf-8"))
    sources = {r["source_id"]: r for r in manifest["records"]}
    with TestClient(app) as client:
        for row in checkpoint["documents"]:
            document = runtime["repository"].get_document(document_id=row["document_id"])
            path = f"/v1/rag/documents/{row['document_id']}/review"
            payload = {
                "tenant_id": tenant,
                "expected_revision": document.governance.approval_revision,
                "reason": "awaiting_independent_clinical_review",
            }
            if document.governance.approval_status == "draft":
                submitted = client.post(path + "/submit", headers=headers, json=payload)
                submitted.raise_for_status()
                current = submitted.json()
                assert current["approval_status"] == "pending_review" and current["reviewed_by"] is None
                # Real stale revision protection; no fabricated update or medical decision.
                assert client.post(path + "/submit", headers=headers, json=payload).status_code == 409
            else:
                assert document.governance.approval_status == "pending_review"
                current = {
                    "approval_status": "pending_review",
                    "reviewed_by": None,
                    "approval_revision": document.governance.approval_revision,
                }
            # The submitting credential has no review permission; this cannot approve a document.
            assert client.post(path + "/approve", headers=headers, json=payload).status_code == 403
            assert (
                client.post(
                    path + "/submit", headers=headers, json={**payload, "tenant_id": "another-tenant"}
                ).status_code
                == 403
            )
            source = sources[row["source_id"]]
            chunks = runtime["repository"].list_document_chunks(tenant_id=tenant, document_id=row["document_id"])
            packet.append(
                {
                    "source_id": row["source_id"],
                    "document_id": row["document_id"],
                    "source_url": source["url"],
                    "text_sha256": source["text_sha256"],
                    "license_id": source["license_id"],
                    "text_path": source["text_path"],
                    "review_status": "PENDING_INDEPENDENT_REVIEW",
                    "reviewer": None,
                    "reference_answer": None,
                    "claim_support_labels": None,
                    "citation_assessments": None,
                    "evidence_chunks": [
                        {"chunk_id": chunk.chunk_id, "start_offset": chunk.start_offset, "end_offset": chunk.end_offset}
                        for chunk in chunks
                    ],
                }
            )
            transitions.append({"document_id": row["document_id"], **current})
    generated = runtime["service"].answer(tenant_id=tenant, question="general medical information")
    assert generated.insufficient_evidence and not generated.citations and runtime["llm"].calls == 0
    output = Path("artifacts/evidence/knowledge_review") / uuid4().hex
    output.mkdir(parents=True)
    packet_path = output / "independent-review-packet.json"
    packet_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tenant": tenant,
                "clinical_approval_claimed": False,
                "generation_executed": False,
                "documents": packet,
                "evaluation_requirements": {
                    "faithfulness": "Actual generated answer and independent per-claim support judgments",
                    "answer_correctness": "Independent reviewed reference answer and correctness judgment",
                    "citation_accuracy": "Verified exact source spans and independent citation support labels",
                    "conflicts": "Independent adjudication of contradictory, temporal or population-specific evidence",
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    result = {
        "transport": "Actual JWT and ASGI API with PostgreSQL in isolated stack",
        "documents_pending_review": len(packet),
        "transitions": transitions,
        "stale_revision_denied": True,
        "cross_tenant_denied": True,
        "submitter_cannot_approve": True,
        "actual_human_reviews": 0,
        "generation_calls": 0,
        "faithfulness": None,
        "answer_correctness": None,
        "citation_accuracy": None,
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    record_task(
        "kb_independent_review_submission",
        "COMPLETED",
        acceptance=[
            "Real collected documents submitted to durable local pending-review workflow",
            "No reviewer or approval simulated",
            "Submitter approval and cross-tenant access denied",
            "Stale revision rejected",
            "Evaluation packet keeps clinical labels empty",
        ],
        evidence=[str(path), str(packet_path)],
        details={"documents_pending_review": len(packet), "clinical_approvals": 0},
    )
    record_task(
        "rag_clinical_generation_evaluation",
        "BLOCKED",
        acceptance=["Actual independent corpus review", "Policy-permitted generation", "Reviewed evaluation labels"],
        evidence=[str(path), str(packet_path)],
        blockers=[
            "Independent clinical reviewers, reference answers and approved generation/evaluation provider missing"
        ],
        details={"faithfulness": None, "answer_correctness": None, "citation_accuracy": None},
    )
    print(json.dumps({"documents_pending_review": len(packet), "clinical_approvals": 0}), flush=True)


if __name__ == "__main__":
    main()
