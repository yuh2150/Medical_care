import time
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from medical_ai.api.api.rag import router
from medical_ai.platform.observability.rag_ingestion import PrometheusRagIngestionObserver


def test_upload_telemetry_counts_new_chunks_but_not_deduped_chunks(monkeypatch):
    monkeypatch.setenv('DEV_AUTH_BYPASS', 'true')
    counter = PrometheusRagIngestionObserver.requests.labels(outcome='indexed')
    before = counter._value.get()
    chunks_before = PrometheusRagIngestionObserver.chunks._value.get()
    observer = PrometheusRagIngestionObserver()
    observer.record(outcome='indexed', seconds=0.1, chunks=3)
    observer.record(outcome='deduplicated', seconds=0.1, chunks=0)
    assert counter._value.get() == before + 1
    assert PrometheusRagIngestionObserver.chunks._value.get() == chunks_before + 3


def test_upload_uses_worker_thread_and_observes_real_result(monkeypatch):
    import threading

    monkeypatch.setenv('DEV_AUTH_BYPASS', 'true')
    recorded, thread_names = [], []

    class Service:
        def ingest(self, **_kwargs):
            thread_names.append(threading.current_thread().name)
            time.sleep(0.01)
            return SimpleNamespace(document=SimpleNamespace(document_id='test-document', raw_uri='s3://test/document'),
                                   chunks_indexed=2, prepared=False, deduplicated=False)

    app = FastAPI()
    app.state.container = SimpleNamespace(rag_service=Service(),
        rag_ingestion_observer=SimpleNamespace(record=lambda **kwargs: recorded.append(kwargs)))
    app.include_router(router)
    with TestClient(app) as client:
        response = client.post('/v1/rag/upload', data={'tenant_id':'default'},
                               files={'file':('test.txt', b'Synthetic test document', 'text/plain')})
    assert response.status_code == 200
    assert recorded[0]['outcome'] == 'indexed' and recorded[0]['chunks'] == 2
    assert 'worker' in thread_names[0].lower()


@pytest.mark.parametrize('flag', ['MEDICALCARE_TRAINING_ENABLED', 'CARE_CLINICAL_ENABLED',
    'ASSISTANT_CLINICAL_ENABLED', 'MODEL_RELEASE_OPERATIONS_ENABLED', 'AI08_SYNTHETIC_DEMO_ENABLED'])
def test_ingestion_only_factory_rejects_clinical_or_training_enablement_before_connections(monkeypatch, flag):
    from medical_ai.bootstrap import rag_ingestion

    monkeypatch.setenv(flag, 'true')
    settings = SimpleNamespace(rag_synthetic_demo_mode=False, rag_knowledge_classification='restricted',
                               rag_outbound_llm_policy='blocked')
    monkeypatch.setattr(rag_ingestion.ApplicationSettings, 'from_env', lambda: settings)
    with pytest.raises(RuntimeError, match='must remain disabled'):
        rag_ingestion.create_app()
