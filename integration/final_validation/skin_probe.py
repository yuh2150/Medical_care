"""Real HTTP/store validation on isolated staging. Never emit credentials or medical bodies."""

from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path

import requests
from jose import jwt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def env(path):
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)


def main():
    scope = json.loads((ROOT / ".cache/care-staging/scope.json").read_text())
    assert scope["database"] == "medicalcare_staging"
    fixtures = json.loads((ROOT / ".cache/care-staging/fixtures.json").read_text())
    credentials = env(ROOT / ".cache/care-staging/runtime.env")
    ai = env(ROOT / ".cache/rag-staging/api.env")
    base = "http://127.0.0.1:3330/api/v1"
    session = requests.Session()
    session.trust_env = False
    checks = []

    def check(name, condition):
        checks.append({"check": name, "passed": bool(condition)})
        assert condition, name

    def token(tenant="skin-validation", role="admin"):
        claims = {
            "sub": "skin-validation-operator",
            "tenant_id": tenant,
            "roles": [role],
            "scope": "ml:infer",
            "iss": ai["JWT_ISSUER"],
            "aud": ai["JWT_AUDIENCE"],
            "iat": int(time.time()),
            "exp": int(time.time()) + 300,
        }
        return {"Authorization": "Bearer " + jwt.encode(claims, ai["JWT_SECRET"], algorithm="HS256")}

    def login(role):
        result = session.post(
            base + "/auth/login",
            json={"email": fixtures["users"][role]["email"], "password": credentials["STAGING_FIXTURE_PASSWORD"]},
            timeout=20,
        )
        result.raise_for_status()
        return {"Authorization": "Bearer " + result.json()["data"]["accessToken"]}

    output = ROOT.parent / "verification/skin-integration/http-staging.json"
    try:
        image = (ROOT / "artifacts/scin/smoke_benchmark_v2/synthetic_benchmark.png").read_bytes()
        check(
            "canonical AI readiness", session.get("http://127.0.0.1:18808/health/ready", timeout=20).status_code == 200
        )
        check("Core readiness after rebuild", session.get(base + "/health/ready", timeout=20).status_code == 200)
        check(
            "Core requires authentication",
            session.get(base + "/assistant/skin-research/status", timeout=20).status_code == 401,
        )
        admin, patient = login("admin"), login("patient")
        check(
            "patient forbidden",
            session.get(base + "/assistant/skin-research/status", headers=patient, timeout=20).status_code == 403,
        )
        result = session.get(base + "/assistant/skin-research/status", headers=admin, timeout=20)
        check(
            "research explicitly enabled, release blocked",
            result.json()["data"] == {"enabled": True, "release": "BLOCKED", "mode": "research_only"},
        )
        response = session.post(
            base + "/assistant/skin-research/predict",
            headers=admin,
            files={"file": ("synthetic.png", image, "image/png")},
            timeout=60,
        )
        response.raise_for_status()
        value = response.json()["data"]
        check(
            "FE proxy Core AI inference remains abstained",
            value["status"] == "ABSTAINED" and value["abstained"] and value["release"] == "BLOCKED",
        )
        check(
            "uncalibrated OOD holds preserved",
            {"MODEL_NOT_QUALIFIED", "CALIBRATION_UNAVAILABLE", "OOD_NOT_VALIDATED"}.issubset(
                value["abstention_reasons"]
            ),
        )
        check(
            "no internal paths or medical severity", not any(k in value for k in ("model_uri", "severity", "diagnosis"))
        )
        artifact = value["gradcam_artifact_id"]
        check("GradCAM generated", value["explanation_status"] == "AVAILABLE" and bool(artifact))
        response = session.get(base + f"/assistant/skin-research/artifacts/{artifact}", headers=admin, timeout=20)
        check(
            "authenticated PNG roundtrip through Core MinIO",
            response.status_code == 200 and response.content.startswith(b"\x89PNG"),
        )
        with Image.open(BytesIO(response.content)) as explanation:
            check("GradCAM dimensions", explanation.size == (224, 224))
        response = session.get(
            f"http://127.0.0.1:18808/v1/vision/artifacts/{artifact}", headers=token("wrong-tenant"), timeout=20
        )
        check("cross-tenant artifact denied", response.status_code == 404)
        check(
            "AI unauthenticated upload denied",
            session.post(
                "http://127.0.0.1:18808/v1/predict", files={"file": ("test.png", image, "image/png")}, timeout=20
            ).status_code
            == 401,
        )
        check(
            "corrupt image rejected",
            session.post(
                base + "/assistant/skin-research/predict",
                headers=admin,
                files={"file": ("bad.png", b"not an image", "image/png")},
                timeout=20,
            ).status_code
            == 400,
        )
        buffer = BytesIO()
        Image.new("RGB", (224, 224), "white").save(buffer, format="PNG")
        response = session.post(
            "http://127.0.0.1:18808/v1/predict",
            headers=token(),
            files={"file": ("blank.png", buffer.getvalue(), "image/png")},
            timeout=20,
        )
        check(
            "blank image rejected as insufficient",
            response.status_code == 200 and response.json()["status"] == "INVALID_IMAGE",
        )
        response = session.post(
            base + "/assistant/skin-research/predict",
            headers=admin,
            files={"file": ("blank.png", buffer.getvalue(), "image/png")},
            timeout=20,
        )
        check("Core reports insufficient image quality as validation error", response.status_code == 400)
        response = session.post(
            base + "/assistant/skin-research/predict",
            headers=patient,
            files={"file": ("test.png", image, "image/png")},
            timeout=20,
        )
        check("patient cannot invoke research inference", response.status_code == 403)
        payload = {"status": "PASS", "checks": checks, "synthetic_only": True, "clinical_release": "BLOCKED"}
    except Exception:
        payload = {"status": "FAIL", "checks": checks, "clinical_release": "BLOCKED"}
        raise
    finally:
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"PASS: {len(checks)} real HTTP/store checks; model release remains BLOCKED")


if __name__ == "__main__":
    main()
