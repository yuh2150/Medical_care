"""Exercise the real Admin document lifecycle through Next/Core and isolated stores."""

import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(ROOT / "src"))
    from qdrant_client import QdrantClient, models

    from medical_ai.core.settings import ApplicationSettings
    from medical_ai.platform.storage.s3_object_store import S3ObjectStore
    from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository

    env = dotenv_values(ROOT / ".cache/care-staging/runtime.env")
    scope = json.loads((ROOT / ".cache/care-staging/scope.json").read_text())
    assert scope["database"] == "medicalcare_staging" and not scope["clinical_enabled"]
    fixture = json.loads((ROOT / ".cache/care-staging/fixtures.json").read_text())
    rag = dotenv_values(ROOT / ".cache/rag-staging/api.env")
    assert rag["DATABASE_URL"].endswith("@127.0.0.1:55435/rag_staging")
    os.environ.update({k: v for k, v in rag.items() if v is not None})
    repository = PostgresDocumentRepository(rag["DATABASE_URL"])
    storage = S3ObjectStore(ApplicationSettings.from_env())
    index = QdrantClient(url=rag["QDRANT_URL"], check_compatibility=False)
    cases = []
    result = {
        "tested_at": datetime.now(UTC).isoformat(),
        "synthetic_only": True,
        "real_stores": ["MongoDB", "PostgreSQL", "MinIO", "Qdrant"],
        "cases": cases,
        "status": "FAIL",
    }
    output = ROOT / ".cache/final-integration/documents-runtime.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    def check(name, condition):
        assert condition, name
        cases.append(name)

    try:
        with httpx.Client(base_url="http://127.0.0.1:3330/api/v1", timeout=90, trust_env=False) as client:

            def login(role):
                response = client.post(
                    "/auth/login",
                    json={"email": fixture["users"][role]["email"], "password": env["STAGING_FIXTURE_PASSWORD"]},
                )
                assert response.status_code == 200, "Staging login failed"
                return {"Authorization": "Bearer " + response.json()["data"]["accessToken"]}

            admin, patient = login("admin"), login("patient")
            check("unauthenticated catalog denied", client.get("/documents").status_code == 401)
            check("non-admin catalog denied", client.get("/documents", headers=patient).status_code == 403)
            marker = uuid4().hex
            content = (
                "Fictional document validation "
                + marker
                + ". The fictional help desk opens at 09:00 and the fictional library closes at 18:00. Synthetic integration fixture only."
            ).encode()
            name = "final-" + marker + ".txt"
            response = client.post(
                "/documents",
                headers=admin,
                data={"category": "final-validation"},
                files={"file": (name, content, "text/plain")},
            )
            check("upload accepted through Next and Core", response.status_code == 201)
            doc = response.json()["data"]
            result["document_id"] = doc["id"]
            check(
                "checksum and storage metadata returned",
                doc["checksum"] == sha256(content).hexdigest() and doc["storage_key"].startswith("s3://"),
            )
            check(
                "renamed duplicate rejected",
                client.post(
                    "/documents", headers=admin, files={"file": ("duplicate.txt", content, "text/plain")}
                ).status_code
                == 409,
            )
            for _ in range(60):
                current = client.get("/documents/" + doc["id"], headers=admin).json()["data"]
                if current["processing_status"] in {"indexed", "failed"}:
                    break
                time.sleep(3)
            check("background canonical ingestion indexed", current["processing_status"] == "indexed")
            canonical_id = re.search(r"/raw/([^/]+)/", doc["storage_key"]).group(1)
            document = repository.get_document(document_id=canonical_id)
            chunks = repository.list_document_chunks(tenant_id="final-documents-staging", document_id=canonical_id)
            filters = models.Filter(
                must=[
                    models.FieldCondition(key="tenant_id", match=models.MatchValue(value="final-documents-staging")),
                    models.FieldCondition(key="document_id", match=models.MatchValue(value=canonical_id)),
                ]
            )
            check(
                "raw storage hash matches original",
                sha256(storage.get_bytes(document.raw_uri)).hexdigest() == doc["checksum"],
            )
            check("normalized artifact exists", storage.exists(document.normalized_uri))
            check(
                "PostgreSQL chunks match Qdrant vector count",
                len(chunks) > 0
                and index.count(rag["QDRANT_COLLECTION"], count_filter=filters, exact=True).count == len(chunks),
            )
            check(
                "medical governance remains draft and non-retrievable",
                document.governance.approval_status == "draft" and not document.governance.is_retrievable(),
            )
            mongo = subprocess.run(
                [
                    "docker",
                    "exec",
                    "medicalcare-staging-api-1",
                    "node",
                    "-e",
                    "const m=require('mongoose');(async()=>{if(!process.env.STAGING_ISOLATED)throw Error('scope');await m.connect(process.env.MONGO_URI);const d=await m.connection.db.collection('documents').findOne({_id:new m.Types.ObjectId('"
                    + doc["id"]
                    + "')});console.log(JSON.stringify({exists:!!d,binary:!!(d?.data||d?.buffer),checksum:d?.checksum}));await m.disconnect()})().catch(()=>process.exit(1))",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            metadata = json.loads(mongo.stdout.strip())
            check(
                "Mongo stores metadata without binary",
                metadata["exists"] and not metadata["binary"] and metadata["checksum"] == doc["checksum"],
            )
            check(
                "metadata update succeeds",
                client.patch(
                    "/documents/" + doc["id"],
                    headers=admin,
                    json={"filename": "updated-" + name, "category": "validated"},
                ).status_code
                == 200,
            )
            rows = client.get(
                "/documents", headers=admin, params={"search": marker, "category": "validated", "limit": 1}
            ).json()["data"]
            check(
                "search filter and pagination return persisted record",
                rows["pagination"]["total"] == 1 and len(rows["data"]) == 1,
            )
            downloaded = client.get("/documents/" + doc["id"] + "/download", headers=admin)
            check(
                "authenticated download matches original bytes",
                downloaded.status_code == 200 and downloaded.content == content,
            )
            check(
                "delete accepted as asynchronous operation",
                client.delete("/documents/" + doc["id"], headers=admin).status_code == 202,
            )
            for _ in range(30):
                response = client.get("/documents/" + doc["id"], headers=admin)
                if response.status_code == 404:
                    break
                time.sleep(2)
            check("catalog hides document after synchronized deletion", response.status_code == 404)
            check(
                "raw and normalized storage removed",
                not storage.exists(document.raw_uri) and not storage.exists(document.normalized_uri),
            )
            check(
                "Qdrant vectors removed",
                index.count(rag["QDRANT_COLLECTION"], count_filter=filters, exact=True).count == 0,
            )
            check(
                "PostgreSQL tombstone fences retrieval",
                repository.is_managed_deleted(tenant_id="final-documents-staging", document_id=canonical_id)
                and not repository.get_ready_chunks(
                    tenant_id="final-documents-staging", chunk_ids=[c.chunk_id for c in chunks]
                ),
            )
            result["status"] = "PASS"
    except (AssertionError, httpx.HTTPError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        result["failure_type"] = type(exc).__name__
        if isinstance(exc, AssertionError):
            result["failed_check"] = str(exc)
        raise
    finally:
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {"status": result["status"], "passed_checks": len(cases), "failed_check": result.get("failed_check")}
            )
        )


if __name__ == "__main__":
    main()
