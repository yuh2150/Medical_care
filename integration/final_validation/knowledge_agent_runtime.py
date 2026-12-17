"""Real Next/Core/AI research conversation probe; VAL only, no training or clinical approval."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def verify_papers():
    """Check physical store consistency separately from medical answer approval."""
    import asyncio
    import os
    from hashlib import sha256

    from dotenv import dotenv_values

    from medical_ai.core.settings import ApplicationSettings
    from medical_ai.platform.storage.s3_object_store import S3ObjectStore
    from medical_ai.rag.domain.models import RetrievalFilters
    from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository
    from medical_ai.rag.infrastructure.retrieval.opensearch_index import OpenSearchBm25Retriever

    values = dotenv_values(ROOT / ".cache/skin-staging/api.env")
    os.environ.update({k: v for k, v in values.items() if v is not None})
    pointer = json.loads((ROOT / ".cache/skin-staging/papers-checkpoint.json").read_text())
    receipt = json.loads(Path(pointer["checkpoint"]).read_text())
    manifest_path = ROOT / "artifacts/knowledge/papers-v1/manifest.json"
    assert sha256(manifest_path.read_bytes()).hexdigest() == receipt["corpus_manifest_sha256"]
    manifest = json.loads(manifest_path.read_text())
    sources = {row["source_id"]: row for row in manifest["records"]}
    repository = PostgresDocumentRepository(values["DATABASE_URL"])
    store = S3ObjectStore(ApplicationSettings.from_env())
    assert store._client.list_objects_v2(Bucket=values["S3_BUCKET"], Prefix="agent-skin/").get("KeyCount", 0) == 0
    count = 0
    for row in receipt["documents"]:
        source = sources[row["source_id"]]
        document = repository.get_document(document_id=row["document_id"])
        assert document.tenant_id == receipt["tenant"] and not document.governance.is_retrievable()
        assert document.governance.approval_status == "draft" and store.exists(document.raw_uri)
        chunks = repository.list_document_chunks(tenant_id=receipt["tenant"], document_id=row["document_id"])
        assert len(chunks) == row["chunks"]
        assert all(
            chunk.metadata["doi"] == source["doi"]
            and chunk.metadata["pmcid"] == source["pmcid"]
            and chunk.metadata["document_license_text"] == source["document_license_text"]
            for chunk in chunks
        )
        count += len(chunks)
    session = requests.Session()
    session.trust_env = False
    vectors = session.post(
        values["QDRANT_URL"] + "/collections/" + values["QDRANT_COLLECTION"] + "/points/count",
        json={"exact": True},
        timeout=20,
    )
    vectors.raise_for_status()
    sparse_count = session.get(values["OPENSEARCH_URL"] + "/" + values["OPENSEARCH_INDEX"] + "/_count", timeout=20)
    sparse_count.raise_for_status()
    assert vectors.json()["result"]["count"] == sparse_count.json()["count"] == count
    sparse = OpenSearchBm25Retriever(url=values["OPENSEARCH_URL"], index_name=values["OPENSEARCH_INDEX"])
    candidates = asyncio.run(
        sparse.search(query="acne vulgaris", filters=RetrievalFilters(tenant_id=receipt["tenant"]), limit=5)
    )
    # The real review articles contain treatment claims. Ingestion marks their
    # chunks REVIEW_REQUIRED; verify physical BM25 indexing and serving exclusion
    # independently, rather than relabelling them PASS to obtain a result.
    indexed = session.post(
        values["OPENSEARCH_URL"] + "/" + values["OPENSEARCH_INDEX"] + "/_count",
        json={"query": {"match": {"content": "acne vulgaris"}}},
        timeout=20,
    )
    indexed.raise_for_status()
    assert indexed.json()["count"] > 0
    assert not candidates
    assert not asyncio.run(
        sparse.search(query="acne vulgaris", filters=RetrievalFilters(tenant_id="other-tenant"), limit=5)
    )
    output = ROOT / ".cache/final-integration/papers-store-runtime.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "status": "PASS",
                "tested_at": datetime.now(UTC).isoformat(),
                "documents": len(sources),
                "postgres_chunks": count,
                "qdrant_vectors": count,
                "opensearch_chunks": count,
                "minio_objects_verified": True,
                "doi_license_preserved": True,
                "physical_bm25_matches": indexed.json()["count"],
                "serving_bm25_candidates": len(candidates),
                "quality_gate": "REVIEW_REQUIRED",
                "cross_tenant_empty": True,
                "approval_status": "draft",
                "clinical_generation": False,
                "temporary_raw_uploads_remaining": 0,
            },
            indent=2,
        )
    )
    print("Paper PostgreSQL / MinIO / Qdrant / BM25 consistency PASS", flush=True)


def main():
    from dotenv import dotenv_values

    from medical_ai.ml.skin.data import validate_manifest

    fixtures = json.loads((ROOT / ".cache/care-staging/fixtures.json").read_text())
    credentials = dotenv_values(ROOT / ".cache/care-staging/runtime.env")
    scope = json.loads((ROOT / ".cache/care-staging/scope.json").read_text())
    assert scope["database"] == "medicalcare_staging"
    frame, _ = validate_manifest(ROOT / "artifacts/skin22/prepared-v1")
    predictions = pd.read_csv(ROOT / ".cache/skin22-final/notebook-review/validation-predictions.csv")
    choice = predictions[
        (predictions.calibrated_confidence > 0.9) & (predictions.predicted_label != "Unknown_Normal")
    ].iloc[0]
    assert choice.image_path in set(frame[frame.split == "val"].image_path)
    image = Path(choice.image_path)
    with Image.open(image) as picture:
        mime = Image.MIME[picture.format]
    base = "http://127.0.0.1:3330/api/v1"
    session = requests.Session()
    session.trust_env = False
    checks = []
    result = {
        "status": "FAIL",
        "tested_at": datetime.now(UTC).isoformat(),
        "checks": checks,
        "test_set_used": False,
        "clinical_release": "BLOCKED",
        "real_model": True,
        "scope": "Next proxy -> Nest API -> canonical LangGraph -> frozen ONNX / MinIO / memory",
    }
    output = ROOT / ".cache/final-integration/knowledge-agent-runtime.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    def check(name, condition):
        assert condition, name
        checks.append(name)
        print(name, flush=True)

    def login(role):
        response = session.post(
            base + "/auth/login",
            json={"email": fixtures["users"][role]["email"], "password": credentials["STAGING_FIXTURE_PASSWORD"]},
            timeout=20,
        )
        response.raise_for_status()
        return {"Authorization": "Bearer " + response.json()["data"]["accessToken"]}

    try:
        check(
            "Unauthenticated knowledge access denied",
            session.post(base + "/assistant/knowledge/chat", json={"message": "acne"}, timeout=20).status_code == 401,
        )
        admin, patient = login("admin"), login("patient")
        check(
            "Customer cannot upload research images",
            session.post(
                base + "/assistant/skin-research/analyze",
                headers=patient,
                data={"message": "Research"},
                files={"files": ("image.jpg", image.read_bytes(), mime)},
                timeout=30,
            ).status_code
            == 403,
        )
        response = session.post(
            base + "/assistant/skin-research/analyze",
            headers=admin,
            data={"message": "Tôi đang bị bệnh gì?", "xai_method": "gradcam"},
            files={"files": ("image", image.read_bytes(), mime)},
            timeout=75,
        )
        check("Image conversation returns canonical response", response.status_code == 201)
        value = response.json()["data"]
        check("Research release stays blocked", value["escalated"] and value["skin_analysis"]["release"] == "BLOCKED")
        observation = value["skin_analysis"]["images"][0]
        check(
            "Frozen model returns calibrated top-K",
            observation["calibration_status"] == "CALIBRATED" and len(observation["top_predictions"]) == 3,
        )
        artifact = observation["gradcam_artifact_id"]
        response = session.get(base + "/assistant/skin-research/artifacts/" + artifact, headers=admin, timeout=30)
        check(
            "Authenticated Grad-CAM PNG fetched through Core",
            response.status_code == 200 and response.content.startswith(b"\x89PNG\r\n\x1a\n"),
        )
        check(
            "Customer cannot read research Grad-CAM",
            session.get(
                base + "/assistant/skin-research/artifacts/" + artifact, headers=patient, timeout=30
            ).status_code
            == 403,
        )
        conversation = value["conversation_id"]
        followup = session.post(
            base + "/assistant/knowledge/chat",
            headers=admin,
            json={"message": "Bệnh này có nguy hiểm không?", "conversation_id": conversation},
            timeout=65,
        )
        check(
            "Follow-up preserves conversation ID",
            followup.status_code == 201 and followup.json()["data"]["conversation_id"] == conversation,
        )
        reply = followup.json()["data"]
        check(
            "Follow-up uses RAG without resending image inference",
            reply["skin_analysis"] is None
            and "rag" in reply["specialists_used"]
            and "ml_inference" not in reply["specialists_used"],
        )
        check("Unapproved evidence cannot produce a clinical answer", reply["escalated"])
        check(
            "Conversation context can be cleared",
            session.delete(
                base + "/assistant/knowledge/conversations/" + conversation, headers=admin, timeout=30
            ).status_code
            == 204,
        )
        check(
            "Invalid conversation ID rejected",
            session.post(
                base + "/assistant/knowledge/chat",
                headers=admin,
                json={"message": "acne", "conversation_id": "../invalid"},
                timeout=20,
            ).status_code
            == 400,
        )
        result.update(status="PASS", followup_tools=reply["specialists_used"], citation_count=len(reply["citations"]))
    finally:
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
