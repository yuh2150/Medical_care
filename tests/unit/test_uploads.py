from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient
from jose import jwt
from PIL import Image

from medical_ai.api.dependencies.uploads import (
    DOCUMENT_LIMIT,
    validated_document,
    validated_image,
    validated_skin_image,
)
from medical_ai.bootstrap.api import create_app


def _image_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (2, 2), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_content_is_verified_against_media_type():
    valid = UploadFile(filename="patient.png", file=BytesIO(_image_bytes()), headers={"content-type": "image/png"})
    content, mime, suffix = asyncio.run(validated_image(valid))
    assert content and (mime, suffix) == ("image/png", ".png")

    forged = UploadFile(filename="fake.png", file=BytesIO(b"not an image"), headers={"content-type": "image/png"})
    with pytest.raises(HTTPException) as error:
        asyncio.run(validated_image(forged))
    assert error.value.status_code == 400


def test_image_upload_strips_exif_metadata():
    buffer = BytesIO()
    image = Image.new("RGB", (4, 4), "red")
    exif = Image.Exif()
    exif[0x010E] = "patient-name-must-not-persist"
    image.save(buffer, format="JPEG", exif=exif)
    upload = UploadFile(
        filename="lesion.jpg", file=BytesIO(buffer.getvalue()),
        headers={"content-type": "image/jpeg"},
    )
    content, _, _ = asyncio.run(validated_image(upload))
    assert b"patient-name-must-not-persist" not in content
    with Image.open(BytesIO(content)) as sanitized:
        assert not sanitized.getexif()


def test_skin_inference_rejects_unsupported_grayscale_modality():
    buffer = BytesIO()
    Image.new("L", (32, 32), 128).save(buffer, format="PNG")
    upload = UploadFile(
        filename="scan.png", file=BytesIO(buffer.getvalue()), headers={"content-type": "image/png"},
    )
    with pytest.raises(HTTPException) as error:
        asyncio.run(validated_skin_image(upload))
    assert error.value.status_code == 400


def test_document_rejects_invalid_signature_and_oversize():
    bad_pdf = UploadFile(filename="report.pdf", file=BytesIO(b"not pdf"), headers={"content-type": "application/pdf"})
    with pytest.raises(HTTPException) as error:
        asyncio.run(validated_document(bad_pdf))
    assert error.value.status_code == 400

    huge = UploadFile(filename="report.pdf", file=BytesIO(b"%PDF-" + b"x" * DOCUMENT_LIMIT), headers={"content-type": "application/pdf"})
    with pytest.raises(HTTPException) as error:
        asyncio.run(validated_document(huge))
    assert error.value.status_code == 413


def test_document_accepts_valid_utf8_text():
    file = UploadFile(filename="guide.txt", file=BytesIO("hướng dẫn".encode()), headers={"content-type": "text/plain"})
    content, mime, name = asyncio.run(validated_document(file))
    assert content.decode() == "hướng dẫn"
    assert (mime, name) == ("text/plain", "guide.txt")


def test_upload_routes_reject_bad_content_before_storage(monkeypatch):
    monkeypatch.setenv("API_KEY", "public")
    monkeypatch.setenv("INTERNAL_API_KEY", "internal")
    monkeypatch.setenv("JWT_SECRET", "secret")
    monkeypatch.setenv("JWT_ISSUER", "medical-care")
    monkeypatch.setenv("JWT_AUDIENCE", "medical-care-api")
    from medical_ai.api.dependencies.auth import get_auth_settings
    get_auth_settings.cache_clear()
    token = jwt.encode({
        "sub": "user-1", "tenant_id": "default", "roles": ["clinical_user"], "scope": "ml:infer",
        "iss": "medical-care", "aud": "medical-care-api", "exp": datetime.now(UTC) + timedelta(minutes=5),
    }, "secret", algorithm="HS256")
    app = create_app()
    with TestClient(app) as client:
        image = client.post("/v1/jobs", headers={"Authorization": f"Bearer {token}"}, files={"file": ("x.png", b"invalid", "image/png")})
        document = client.post("/v1/rag/upload", headers={"X-Internal-API-Key": "internal"},
                               files={"file": ("x.pdf", b"invalid", "application/pdf")})
    assert image.status_code == 400
    assert document.status_code == 400
