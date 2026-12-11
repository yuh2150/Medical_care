from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from jose import jwt

from medical_ai.bootstrap.api import create_app


def _token(*, roles=None, scope="", tenant_id="clinic-a", subject="user-1", expires=True):
    claims = {
        "sub": subject, "tenant_id": tenant_id, "roles": roles if roles is not None else ["clinical_user"],
        "scope": scope, "iss": "medical-care", "aud": "medical-care-api",
    }
    if expires:
        claims["exp"] = datetime.now(UTC) + timedelta(minutes=5)
    return jwt.encode(claims, "test-secret", algorithm="HS256")


def _configure_jwt(monkeypatch):
    monkeypatch.setenv("JWT_SECRET", "test-secret")
    monkeypatch.setenv("JWT_ISSUER", "medical-care")
    monkeypatch.setenv("JWT_AUDIENCE", "medical-care-api")
    from medical_ai.api.dependencies.auth import get_auth_settings
    get_auth_settings.cache_clear()


def test_public_jwt_cannot_call_internal_route(monkeypatch):
    _configure_jwt(monkeypatch)
    with TestClient(create_app()) as client:
        response = client.get("/internal/debug/model", headers={"Authorization": f"Bearer {_token(scope='rag:read') }"})
    assert response.status_code == 401


def test_internal_jwt_requires_role_and_scope(monkeypatch):
    _configure_jwt(monkeypatch)
    with TestClient(create_app()) as client:
        no_scope = client.get("/internal/debug/model", headers={"Authorization": f"Bearer {_token(roles=['service'])}"})
        allowed = client.get("/internal/debug/model", headers={"Authorization": f"Bearer {_token(roles=['service'], scope='internal:write')}"})
    assert no_scope.status_code == 401
    assert allowed.status_code == 200


def test_jwt_requires_expiry_and_tenant(monkeypatch):
    _configure_jwt(monkeypatch)
    with TestClient(create_app()) as client:
        no_exp = client.post("/predict", json={"features": [1]}, headers={"Authorization": f"Bearer {_token(expires=False)}"})
        no_tenant = client.post("/predict", json={"features": [1]}, headers={"Authorization": f"Bearer {_token(tenant_id='')}"})
    assert no_exp.status_code == 401
    assert no_tenant.status_code == 401


def test_rag_rejects_cross_tenant_and_missing_scope(monkeypatch):
    _configure_jwt(monkeypatch)
    with TestClient(create_app()) as client:
        cross_tenant = client.post(
            "/v1/rag/chat", json={"question": "guidance", "tenant_id": "clinic-b"},
            headers={"Authorization": f"Bearer {_token(scope='rag:read')}"},
        )
        no_scope = client.post(
            "/v1/rag/chat", json={"question": "guidance", "tenant_id": "clinic-a"},
            headers={"Authorization": f"Bearer {_token()}"},
        )
        no_role = client.post(
            "/v1/rag/chat", json={"question": "guidance", "tenant_id": "clinic-a"},
            headers={"Authorization": f"Bearer {_token(roles=[], scope='rag:read')}"},
        )
    assert cross_tenant.status_code == 403
    assert no_scope.status_code == 403
    assert no_role.status_code == 403


def test_reconcile_endpoint_is_dry_run_and_tenant_bound(monkeypatch):
    from types import SimpleNamespace

    _configure_jwt(monkeypatch)
    calls = []
    app = create_app()
    app.state.container = SimpleNamespace(
        settings=SimpleNamespace(qdrant_collection="rag-test"),
        rag_service=SimpleNamespace(reconcile=lambda **kwargs: calls.append(kwargs) or {
            "truncated": False, "db_chunk_count": 1, "qdrant_point_count": 0,
            "orphan_chunks": [{"chunk_id": "c1"}], "orphan_vectors": [],
        }),
    )
    with TestClient(app) as client:
        headers = {"Authorization": f"Bearer {_token(roles=['service'], scope='internal:write')}"}
        allowed = client.get("/v1/rag/admin/sync-check?tenant_id=clinic-a", headers=headers)
        denied = client.get("/v1/rag/admin/sync-check?tenant_id=clinic-b", headers=headers)
    assert allowed.status_code == 200
    assert allowed.json()["orphan_chunks_count"] == 1
    assert denied.status_code == 403
    assert calls == [{"tenant_id": "clinic-a", "limit": 20000, "dry_run": True}]


def test_lifecycle_mutations_require_personal_admin_jwt_and_tenant(monkeypatch):
    from types import SimpleNamespace

    _configure_jwt(monkeypatch)
    promoted = []
    app = create_app()
    app.state.container = SimpleNamespace(rag_service=SimpleNamespace(
        promote_prepared=lambda **kwargs: promoted.append(kwargs) or True,
    ))
    path = "/v1/rag/documents/prepared/promote?tenant_id=clinic-a&expected_revision=1"
    with TestClient(app) as client:
        clinical = client.post(path, headers={"Authorization": f"Bearer {_token(scope='internal:write rag:manage')}"})
        wrong_tenant = client.post(path, headers={"Authorization": f"Bearer {_token(roles=['admin'], scope='internal:write rag:manage', tenant_id='clinic-b')}"})
        admin = client.post(path, headers={"Authorization": f"Bearer {_token(roles=['admin'], scope='internal:write rag:manage')}"})
        backfill_denied = client.post(
            "/v1/rag/admin/legacy-documents/doc/backfill?tenant_id=clinic-a&declared_current_id=doc&plan_token=fake",
            headers={"Authorization": f"Bearer {_token(roles=['service'], scope='internal:write rag:manage')}"},
        )
        retire_denied = client.delete("/v1/rag/documents/doc?tenant_id=clinic-a",
            headers={"Authorization": f"Bearer {_token(roles=['service'], scope='internal:write rag:manage')}"})
    assert clinical.status_code == 401 or clinical.status_code == 403
    assert wrong_tenant.status_code == 403
    assert admin.status_code == 200
    assert backfill_denied.status_code == retire_denied.status_code == 403
    assert promoted == [{"tenant_id": "clinic-a", "document_id": "prepared",
                         "expected_revision": 1, "actor_id": "user-1"}]


def test_orphan_inventory_api_requires_admin_jwt_and_rejects_cross_tenant(monkeypatch):
    from types import SimpleNamespace

    from tests.rag.test_canonical_runtime import build_service

    _configure_jwt(monkeypatch)
    service = build_service()
    app = create_app()
    app.state.container = SimpleNamespace(rag_service=service)
    path = "/v1/rag/admin/orphan-inventory/qdrant?tenant_id=clinic-a"
    with TestClient(app) as client:
        denied = client.get(path, headers={"Authorization": f"Bearer {_token(roles=['service'], scope='internal:write rag:manage')}"})
        other = client.get(path, headers={"Authorization": f"Bearer {_token(roles=['admin'], scope='internal:write rag:manage', tenant_id='clinic-b')}"})
        allowed = client.get(path, headers={"Authorization": f"Bearer {_token(roles=['admin'], scope='internal:write rag:manage')}"})
    assert denied.status_code == other.status_code == 403
    assert allowed.status_code == 200
    assert allowed.json()["read_only"] is True


def test_rag_backend_timeout_returns_generic_503_without_phi(monkeypatch, capsys):
    from types import SimpleNamespace

    from tests.rag.test_canonical_runtime import build_service

    _configure_jwt(monkeypatch)
    service = build_service()
    monkeypatch.setattr(service._index, "search", lambda **_: (_ for _ in ()).throw(TimeoutError("patient-secret")))
    app = create_app()
    app.state.container = SimpleNamespace(rag_service=service)
    with TestClient(app) as client:
        response = client.post("/v1/rag/chat", json={"question": "patient-secret", "tenant_id": "clinic-a"},
                               headers={"Authorization": f"Bearer {_token(scope='rag:read')}"})
    assert response.status_code == 503
    assert response.json()["detail"] == "RAG retrieval is temporarily unavailable"
    assert "patient-secret" not in str(response.json()) + capsys.readouterr().out


def test_job_creation_persists_verified_owner(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    from PIL import Image

    _configure_jwt(monkeypatch)
    stored = []

    class Uow:
        def __enter__(self):
            self.jobs = SimpleNamespace(add=stored.append)
            return self

        def __exit__(self, *_):
            return False

        def commit(self):
            pass

    data = BytesIO()
    Image.new("RGB", (2, 2)).save(data, format="PNG")
    app = create_app()
    app.state.container = SimpleNamespace(
        object_store=SimpleNamespace(put_bytes=lambda *_args, **_kwargs: "s3://bucket/image.png"),
        unit_of_work=Uow, enqueue_inference_job=lambda *_args: None,
    )
    with TestClient(app) as client:
        response = client.post("/v1/jobs", files={"file": ("patient.png", data.getvalue(), "image/png")},
                               headers={"Authorization": f"Bearer {_token(scope='ml:infer')}"})
    assert response.status_code == 200
    assert stored[0].tenant_id == "clinic-a"
    assert stored[0].owner_id == "user-1"


def test_job_idempotency_is_scoped_to_owner_and_rejects_changed_payload(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    from PIL import Image
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from medical_ai.platform.persistence.sqlalchemy_jobs import Base, SqlAlchemyJobRepository

    _configure_jwt(monkeypatch)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)

    class Uow:
        def __enter__(self):
            self.session = sessions()
            self.jobs = SqlAlchemyJobRepository(self.session)
            return self

        def __exit__(self, exc_type, *_):
            if exc_type:
                self.session.rollback()
            self.session.close()

        def commit(self):
            self.session.commit()

    uploads = []
    dispatched = []
    app = create_app()
    app.state.container = SimpleNamespace(
        object_store=SimpleNamespace(put_bytes=lambda data, *_args, **_kwargs: uploads.append(data) or "s3://bucket/image.png"),
        unit_of_work=Uow, enqueue_inference_job=lambda *args: dispatched.append(args),
    )

    def image(color):
        data = BytesIO()
        Image.new("RGB", (2, 2), color).save(data, format="PNG")
        return data.getvalue()

    def send(client, data, *, tenant="clinic-a", subject="user-1"):
        return client.post("/v1/jobs", files={"file": ("patient.png", data, "image/png")}, headers={
            "Authorization": f"Bearer {_token(scope='ml:infer', tenant_id=tenant, subject=subject)}",
            "Idempotency-Key": "same-key",
        })

    with TestClient(app) as client:
        first = send(client, image("red"))
        same = send(client, image("red"))
        changed = send(client, image("blue"))
        other_owner = send(client, image("red"), subject="user-2")
        other_tenant = send(client, image("red"), tenant="clinic-b")
    assert [first.status_code, same.status_code, changed.status_code,
            other_owner.status_code, other_tenant.status_code] == [200, 200, 409, 200, 200]
    assert first.json()["job_id"] == same.json()["job_id"]
    assert len({first.json()["job_id"], other_owner.json()["job_id"], other_tenant.json()["job_id"]}) == 3
    assert len(uploads) == len(dispatched) == 3


def test_job_creation_survives_broker_failure_with_outbox(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace

    from PIL import Image
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from medical_ai.platform.persistence.sqlalchemy_jobs import (
        Base,
        InferenceJobOutboxRow,
        InferenceJobRow,
        SqlAlchemyJobRepository,
    )

    _configure_jwt(monkeypatch)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)

    class Uow:
        def __enter__(self):
            self.session = sessions()
            self.jobs = SqlAlchemyJobRepository(self.session)
            return self

        def __exit__(self, *_):
            self.session.close()

        def commit(self):
            self.session.commit()

    def broker_down(*_):
        raise ConnectionError("secret-broker-address")

    data = BytesIO()
    Image.new("RGB", (2, 2)).save(data, format="PNG")
    app = create_app()
    app.state.container = SimpleNamespace(
        object_store=SimpleNamespace(put_bytes=lambda *_args, **_kwargs: "s3://bucket/image"),
        unit_of_work=Uow, enqueue_inference_job=broker_down,
    )
    with TestClient(app) as client:
        response = client.post("/v1/jobs", files={"file": ("patient.png", data.getvalue(), "image/png")},
                               headers={"Authorization": f"Bearer {_token(scope='ml:infer')}"})
    assert response.status_code == 200
    with sessions() as session:
        assert session.get(InferenceJobRow, response.json()["job_id"]).status == "queued"
        assert session.get(InferenceJobOutboxRow, response.json()["job_id"]).state == "pending"


def test_shared_api_key_cannot_create_or_read_jobs(monkeypatch):
    monkeypatch.setenv("API_KEY", "shared")
    from medical_ai.api.dependencies.auth import get_auth_settings
    get_auth_settings.cache_clear()
    with TestClient(create_app()) as client:
        created = client.post("/v1/jobs", headers={"X-API-Key": "shared"},
                              files={"file": ("image.png", b"image", "image/png")})
        read = client.get("/v1/jobs/unknown", headers={"X-API-Key": "shared"})
    assert created.status_code == 403
    assert read.status_code == 403


def test_agent_uses_verified_identity_and_permissions(monkeypatch):
    from types import SimpleNamespace

    _configure_jwt(monkeypatch)
    received = []
    app = create_app()
    app.state.container = SimpleNamespace(agent_runner=SimpleNamespace(execute=lambda req: (
        received.append(req) or SimpleNamespace(
            answer="ok", citations=[], escalated=False, escalation_reason=None, request_id=req.request_id,
        )
    )))
    with TestClient(app) as client:
        denied = client.post(
            "/v1/agents/run", json={"message": "help", "tenant_id": "clinic-b"},
            headers={"Authorization": f"Bearer {_token(scope='rag:read')}"},
        )
        allowed = client.post(
            "/v1/agents/run", json={"message": "help", "tenant_id": "clinic-a"},
            headers={"Authorization": f"Bearer {_token(scope='rag:read')}"},
        )
    assert denied.status_code == 403
    assert allowed.status_code == 200
    assert received[0].user_id == "user-1"
    assert received[0].roles == {"clinical_user"}
    assert received[0].scopes == {"rag:read"}


def test_public_agent_cannot_resolve_arbitrary_image_path(monkeypatch):
    _configure_jwt(monkeypatch)
    with TestClient(create_app()) as client:
        response = client.post(
            "/v1/agents/run", json={"message": "classify", "tenant_id": "clinic-a", "image_path": "C:/private/patient.png"},
            headers={"Authorization": f"Bearer {_token(roles=['clinician'], scope='rag:read ml:infer')}"},
        )
        legacy = client.post(
            "/predict_image", json={"image_path": "C:/private/patient.png"},
            headers={"Authorization": f"Bearer {_token(roles=['clinician'], scope='ml:infer')}"},
        )
    assert response.status_code == 403
    assert legacy.status_code == 410


def test_job_result_is_visible_only_to_its_owner_and_tenant(monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from medical_ai.domain.jobs import InferenceJob
    from medical_ai.platform.persistence.sqlalchemy_jobs import Base, SqlAlchemyJobRepository

    _configure_jwt(monkeypatch)
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)

    class Uow:
        def __enter__(self):
            self.session = sessions()
            self.jobs = SqlAlchemyJobRepository(self.session)
            return self

        def __exit__(self, *_):
            self.session.close()

        def commit(self):
            self.session.commit()

    now = datetime.now(UTC)
    with Uow() as uow:
        uow.jobs.add(InferenceJob("job-1", "completed", "s3://images/1", now, now,
                                  tenant_id="clinic-a", owner_id="user-1", predictions={"class": "mel"}))
        uow.commit()
    app = create_app()
    app.state.container = SimpleNamespace(unit_of_work=Uow)
    with TestClient(app) as client:
        owner = client.get("/v1/jobs/job-1/result", headers={"Authorization": f"Bearer {_token(scope='ml:infer')}"})
        outsider = client.get("/v1/jobs/job-1/result", headers={"Authorization": f"Bearer {_token(scope='ml:infer', tenant_id='clinic-b')}"})
        other_user = client.get("/v1/jobs/job-1", headers={"Authorization": f"Bearer {_token(scope='ml:infer', subject='user-2')}"})
        wrong_scope = client.get("/v1/jobs/job-1", headers={"Authorization": f"Bearer {_token(scope='rag:read')}"})
    assert owner.status_code == 200
    assert owner.json()["predictions"] == {"class": "mel"}
    assert outsider.status_code == 404
    assert other_user.status_code == 404
    assert wrong_scope.status_code == 403


def test_missing_credentials_are_rejected_by_default():
    with TestClient(create_app()) as client:
        response = client.post("/predict", json={"features": [0.1, 0.2]})

    assert response.status_code == 401


def test_invalid_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("API_KEY", "expected-key")
    monkeypatch.setenv("INTERNAL_API_KEY", "expected-internal-key")
    from medical_ai.api.dependencies.auth import get_auth_settings

    get_auth_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post(
            "/predict",
            headers={"X-API-Key": "wrong-key"},
            json={"features": [0.1, 0.2]},
        )

    assert response.status_code == 401


def test_dev_bypass_requires_explicit_flag(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "local")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    from medical_ai.api.dependencies.auth import get_auth_settings

    get_auth_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post("/predict", json={"features": [0.1, 0.2]})

    assert response.status_code == 410
