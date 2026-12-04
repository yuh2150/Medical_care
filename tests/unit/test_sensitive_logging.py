from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from medical_ai.bootstrap.api import create_app


def test_legacy_prediction_does_not_log_feature_values(monkeypatch, capsys):
    monkeypatch.setenv("ENVIRONMENT", "local")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    from medical_ai.api.dependencies.auth import get_auth_settings
    get_auth_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.post("/predict", json={"features": [987654321.123]})
    assert response.status_code == 200
    assert "987654321.123" not in capsys.readouterr().out


def test_worker_sanitizes_error_stored_for_job(monkeypatch, capsys):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool

    from medical_ai.platform.persistence.job_delivery import JobDelivery
    from medical_ai.platform.persistence.sqlalchemy_jobs import Base, InferenceJobOutboxRow, InferenceJobRow
    from medical_ai.workers import worker

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        session.add(InferenceJobRow(job_id="job-1", status="queued", input_uri="s3://bucket/image.png"))
        session.add(InferenceJobOutboxRow(job_id="job-1"))

    def fail(*_args, **_kwargs):
        raise ValueError("patient-secret-path")

    monkeypatch.setattr(worker, "create_worker_container", lambda: SimpleNamespace(
        predict_image=SimpleNamespace(execute=fail),
    ))
    monkeypatch.setattr(worker, "_delivery", lambda: JobDelivery(engine, lambda *_: None))
    monkeypatch.setattr(worker, "_get_queue_length", lambda: None)
    monkeypatch.setattr(worker.metrics, "push_metrics", lambda *_args, **_kwargs: None)
    assert worker.run_inference_job.run("job-1", "s3://bucket/image.png") == {"status": "retry_scheduled"}
    with Session(engine) as session:
        job = session.get(InferenceJobRow, "job-1")
        assert job.status == "queued"
        assert job.error_message is None
    assert "patient-secret-path" not in capsys.readouterr().out


def test_request_error_log_omits_exception_message(capsys):
    app = create_app()

    @app.get("/failing-request")
    def failing_request():
        raise RuntimeError("patient-secret-path")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/failing-request")
    assert response.status_code == 500
    assert "patient-secret-path" not in capsys.readouterr().out


def test_audit_log_keeps_identifiers_without_free_text(tmp_path, monkeypatch):
    import json

    from medical_ai.platform import audit

    path = tmp_path / "audit.log"
    monkeypatch.setattr(audit, "_AUDIT_PATH", path)
    audit.log_audit_event("train_triggered", {
        "job_id": "job-1", "status": "queued", "reason": "patient-secret-path",
    })
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["payload"] == {"job_id": "job-1", "status": "queued"}
    assert "patient-secret-path" not in path.read_text(encoding="utf-8")
