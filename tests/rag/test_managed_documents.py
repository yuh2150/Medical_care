from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from jose import jwt
from sqlalchemy import text

from medical_ai.api.dependencies.auth import get_auth_settings
from medical_ai.rag.domain.models import IngestConflict
from tests.rag.managed_fixture import make_app, make_service

TEXT = b'Dermatology melanoma treatment evidence requires specialist review and documented clinical guidance.'


def stage(service, document_id, tenant='clinic-a'):
    return service.managed_documents().stage(tenant_id=tenant, document_id=document_id,
        content=TEXT, mime='text/plain', filename='guide.txt')


def test_stage_process_download_and_delete_are_consistent_and_idempotent():
    service, document_id = make_service(), str(uuid4())
    managed = service.managed_documents()
    manifest = stage(service, document_id)
    assert manifest['size'] == len(TEXT)
    assert managed.download(tenant_id='clinic-a', document_id=document_id)[0] == TEXT
    for _ in range(2):
        result = managed.process(tenant_id='clinic-a', document_id=document_id)
        assert result['processing_status'] == 'indexed'
        assert result['approval_status'] == 'draft'
    chunks = service._repository.list_document_chunks(tenant_id='clinic-a', document_id=document_id)
    assert chunks
    assert not service._repository.get_ready_chunks(tenant_id='clinic-a', chunk_ids=[c.chunk_id for c in chunks])
    for _ in range(2):
        managed.delete(tenant_id='clinic-a', document_id=document_id, actor_id='admin')
    assert service._repository.is_retired(tenant_id='clinic-a', document_id=document_id)
    assert not service._storage._object_store.items
    assert not service._index.list_document_chunk_ids(tenant_id='clinic-a', document_id=document_id)
    with pytest.raises(FileNotFoundError):
        managed.download(tenant_id='clinic-a', document_id=document_id)
    with pytest.raises(IngestConflict):
        stage(service, document_id)


def test_partial_vector_cleanup_failure_fences_retrieval_and_retry_finishes(monkeypatch):
    service, document_id = make_service(), str(uuid4())
    managed = service.managed_documents()
    stage(service, document_id)
    managed.process(tenant_id='clinic-a', document_id=document_id)
    remove = service._index.delete_document
    monkeypatch.setattr(service._index, 'delete_document', lambda **_: (_ for _ in ()).throw(RuntimeError('vector unavailable')))
    with pytest.raises(RuntimeError):
        managed.delete(tenant_id='clinic-a', document_id=document_id, actor_id='admin')
    assert service._repository.is_retired(tenant_id='clinic-a', document_id=document_id)
    assert service._repository.get_source(tenant_id='clinic-a', source_name=document_id + '.txt')[0] is None
    assert service._storage.managed_manifest(tenant_id='clinic-a', document_id=document_id)
    monkeypatch.setattr(service._index, 'delete_document', remove)
    managed.delete(tenant_id='clinic-a', document_id=document_id, actor_id='admin')
    assert not service._storage._object_store.items


def test_delete_during_active_ingestion_does_not_retire_or_delete_source():
    service, document_id = make_service(), str(uuid4())
    manifest = stage(service, document_id)
    service._repository.claim_ingest(document_id=document_id, tenant_id='clinic-a',
        source_name=manifest['source_name'], source_hash=manifest['checksum'], pipeline_version=service._pipeline_version)
    with pytest.raises(ValueError, match='still running'):
        service.managed_documents().delete(tenant_id='clinic-a', document_id=document_id, actor_id='admin')
    assert not service._repository.is_retired(tenant_id='clinic-a', document_id=document_id)
    assert service._storage.exists(manifest['storage_key'])


@pytest.mark.parametrize('parse_failure', [False, True])
def test_delete_before_indexing_and_after_parse_failure_with_real_migration_foreign_keys(monkeypatch, parse_failure):
    service, document_id = make_service(), str(uuid4())
    stage(service, document_id)
    managed = service.managed_documents()
    if parse_failure:
        monkeypatch.setattr(service._parser, 'parse', lambda **_: (_ for _ in ()).throw(ValueError('parse failed')))
        with pytest.raises(ValueError):
            managed.process(tenant_id='clinic-a', document_id=document_id)
    managed.delete(tenant_id='clinic-a', document_id=document_id, actor_id='admin')
    managed.delete(tenant_id='clinic-a', document_id=document_id, actor_id='admin')
    assert service._repository.is_managed_deleted(tenant_id='clinic-a', document_id=document_id)
    assert not service._storage._object_store.items
    with pytest.raises(IngestConflict):
        stage(service, document_id)


def test_worker_finishing_after_expired_lease_and_deletion_cannot_resurrect_vectors(monkeypatch):
    service, document_id = make_service(), str(uuid4())
    stage(service, document_id)
    managed = service.managed_documents()
    embed = service._embeddings.embed_documents

    def delayed_embedding(texts):
        with service._repository._engine.begin() as connection:
            connection.execute(text("UPDATE rag_ingestions SET lease_expires_at = '2000-01-01' WHERE document_id = :id"), {'id': document_id})
        managed.delete(tenant_id='clinic-a', document_id=document_id, actor_id='admin')
        return embed(texts)

    monkeypatch.setattr(service._embeddings, 'embed_documents', delayed_embedding)
    with pytest.raises(IngestConflict):
        managed.process(tenant_id='clinic-a', document_id=document_id)
    assert service._repository.is_managed_deleted(tenant_id='clinic-a', document_id=document_id)
    assert service._repository.get_document(document_id=document_id) is None
    assert not service._index.list_document_chunk_ids(tenant_id='clinic-a', document_id=document_id)
    assert not service._storage._object_store.items


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv('JWT_SECRET', 'managed-document-test-secret-at-least-32-characters')
    monkeypatch.setenv('JWT_ISSUER', 'managed-test')
    monkeypatch.setenv('JWT_AUDIENCE', 'medical-ai-test')
    monkeypatch.setenv('DEV_AUTH_BYPASS', 'false')
    get_auth_settings.cache_clear()
    with TestClient(make_app()) as test_client:
        yield test_client
    get_auth_settings.cache_clear()


def headers(tenant='clinic-a', roles=None, scope='internal:write rag:manage'):
    return {'Authorization': 'Bearer ' + jwt.encode({'sub': 'admin-test', 'tenant_id': tenant,
        'roles': roles or ['admin'], 'scope': scope, 'iss': 'managed-test', 'aud': 'medical-ai-test',
        'exp': datetime.now(UTC) + timedelta(minutes=5)}, 'managed-document-test-secret-at-least-32-characters', algorithm='HS256')}


def test_http_auth_validation_tenant_isolation_and_download(client):
    path = '/v1/rag/admin/documents/' + str(uuid4())
    assert client.get(path + '/file').status_code == 401
    assert client.get(path + '/file', headers=headers(roles=['service'])).status_code == 403
    assert client.get(path + '/file', headers=headers(scope='internal:write')).status_code == 403
    bad = client.put(path + '/file', headers=headers(), files={'file': ('bad.pdf', b'not a PDF', 'application/pdf')})
    assert bad.status_code == 400
    assert client.put(path + '/file', headers=headers(), files={'file': ('guide.txt', TEXT, 'text/plain')}).status_code == 200
    assert client.get(path + '/file', headers=headers('clinic-b')).status_code == 404
    assert client.delete(path, headers=headers('clinic-b')).status_code == 200
    assert client.get(path + '/file', headers=headers()).content == TEXT
    assert client.post(path + '/process', headers=headers()).json()['processing_status'] == 'indexed'
    assert client.delete(path, headers=headers()).status_code == 200
    assert client.get(path + '/file', headers=headers()).status_code == 404
