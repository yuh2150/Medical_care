"""Real new-checkpoint inference/Grad-CAM through authenticated ASGI API and MinIO."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_urlsafe
from uuid import uuid4

import pandas as pd
import torch
from fastapi.testclient import TestClient
from jose import jwt

from medical_ai.api.dependencies.auth import get_auth_settings
from medical_ai.bootstrap.api import create_app
from medical_ai.bootstrap.container import build_container
from medical_ai.ml.reliability.dataset_audit import file_sha256
from scripts.project_status import record_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=Path("artifacts/skin_v2/training"))
    parser.add_argument("--evaluation-dir", type=Path, default=Path("artifacts/skin_v2/evaluation"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path("artifacts/skin_v2")
    output = root / "api_evidence" / uuid4().hex
    output.mkdir(parents=True, exist_ok=True)
    criteria = [
        "Authenticated API uses new checkpoint",
        "Real MinIO image and Grad-CAM storage",
        "Unauthorized and cross-tenant requests denied",
        "ABSTAINED and review requirement preserved",
    ]
    record_task("skin_api_new_checkpoint", "IN_PROGRESS", acceptance=criteria)
    os.environ.update(
        ENVIRONMENT="local",
        APP_ENV="local",
        DEV_AUTH_BYPASS="false",
        JWT_SECRET=token_urlsafe(48),
        JWT_ISSUER="isolated-api-test",
        JWT_AUDIENCE="isolated-api-test",
        JWT_ALG="HS256",
        DATABASE_INIT_ON_STARTUP="false",
        MODEL_PRELOAD_ON_STARTUP="false",
        OTEL_TRACING_ENABLED="false",
        APP_DATABASE_URL="postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test",
        S3_ENDPOINT_URL="http://127.0.0.1:58000",
        S3_ACCESS_KEY="isolated-test",
        S3_SECRET_KEY="isolated-test-only-password",
        S3_BUCKET="vision-test-" + uuid4().hex,
        S3_SERVER_SIDE_ENCRYPTION="",
        RAG_OUTBOUND_LLM_POLICY="blocked",
        SKIN_MODEL_CHECKPOINT=str(args.training_dir / "model_best.pt"),
        SKIN_MODEL_METADATA=str(args.training_dir / "inference_metadata.json"),
        SKIN_CALIBRATION_ARTIFACT=str(args.evaluation_dir / "calibration-v1.json"),
        SKIN_OOD_THRESHOLD_ARTIFACT=str(args.evaluation_dir / "no_validated_ood.json"),
        HITL_ENABLED="false",
        AI08_SYNTHETIC_DEMO_ENABLED="false",
    )
    get_auth_settings.cache_clear()
    container = build_container()
    container.object_store._client.create_bucket(Bucket=os.environ["S3_BUCKET"])

    def headers(tenant):
        claims = {
            "sub": "api-verification-user",
            "tenant_id": tenant,
            "roles": ["clinical_user"],
            "scope": "ml:infer",
            "iss": "isolated-api-test",
            "aud": "isolated-api-test",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        }
        return {"Authorization": "Bearer " + jwt.encode(claims, os.environ["JWT_SECRET"], algorithm="HS256")}

    sample = pd.read_csv(root / "dataset/test/manifest.csv").iloc[0]
    with TestClient(create_app(container)) as client:
        unauthorized = client.post("/v1/predict")
        assert unauthorized.status_code == 401
        response = client.post(
            "/v1/predict",
            headers=headers("vision-a"),
            files={"file": ("skin.jpg", Path(sample.image_path).read_bytes(), "image/jpeg")},
        )
        response.raise_for_status()
        body = response.json()
        assert body["model_artifact_hash"] == file_sha256(args.training_dir / "model_best.pt")
        assert body["status"] == "ABSTAINED" and body["abstained"] and body["requires_review"]
        artifact = body["gradcam_artifact_id"]
        assert artifact
        image = client.get(f"/v1/vision/artifacts/{artifact}", headers=headers("vision-a"))
        assert image.status_code == 200 and image.content.startswith(b"\x89PNG")
        cross_tenant = client.get(f"/v1/vision/artifacts/{artifact}", headers=headers("vision-b"))
        assert cross_tenant.status_code == 404
    (output / "gradcam-from-api.png").write_bytes(image.content)
    evidence = {
        "transport": "FastAPI TestClient ASGI, real model and real MinIO; not public deployment",
        "model_sha256": body["model_artifact_hash"],
        "auth_bypass": False,
        "status": body["status"],
        "calibration_status": body["calibration_status"],
        "explanation_status": body["explanation_status"],
        "gradcam_bytes": len(image.content),
        "unauthorized_http": unauthorized.status_code,
        "cross_tenant_http": cross_tenant.status_code,
        "image_id": body["image_id"],
        "gradcam_artifact_id": artifact,
        "test_image_id": sample.image_id,
    }
    path = output / "result.json"
    path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    record_task(
        "skin_api_new_checkpoint",
        "COMPLETED",
        acceptance=criteria,
        evidence=[str(path), str(output / "gradcam-from-api.png")],
        details=evidence,
    )
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
