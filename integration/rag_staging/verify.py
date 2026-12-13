"""Verify real data, security boundaries and every monitoring backend without printing secrets/content."""
import argparse
import hashlib
import json
import os
import ssl
import time
from collections import Counter
from pathlib import Path

import httpx
from qdrant_client import QdrantClient
from qdrant_client import models as qm
from sqlalchemy import select

from medical_ai.core.settings import ApplicationSettings
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository, RagDocumentRow

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / '.cache/rag-staging'


def read_env(name):
    return dict(line.split('=', 1) for line in (RUNTIME / name).read_text(encoding='utf-8').splitlines() if '=' in line)


def retry(check):
    for attempt in range(30):
        try:
            return check()
        except (AssertionError, httpx.HTTPError):
            if attempt == 29:
                raise
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-only', action='store_true', help='Read-only stored batch reconciliation after a restart; performs no upload or historical-counter assertions')
    args = parser.parse_args()
    env = read_env('api.env')
    assert env['DATABASE_URL'].endswith('@127.0.0.1:55435/rag_staging')
    os.environ.update(env)
    batch = json.loads((RUNTIME / 'batch.json').read_text(encoding='utf-8'))
    repo = PostgresDocumentRepository(env['DATABASE_URL'])
    store = S3ObjectStore(ApplicationSettings.from_env())
    vectors = QdrantClient(url=env['QDRANT_URL'])
    with repo._sessions() as session:
        rows = session.scalars(select(RagDocumentRow).where(RagDocumentRow.tenant_id == batch['tenant_id'])).all()
    with repo._sessions() as session:
        assert len(session.scalars(select(RagDocumentRow).where(RagDocumentRow.tenant_id == batch['tenant_id'])).all()) == 5
    documents = [repo.get_document(document_id=row.document_id) for row in rows]
    assert all(d.governance.approval_status == 'draft' and d.governance.classification == 'restricted'
               and not d.governance.is_retrievable() for d in documents)
    actual_chunks = []
    for document in documents:
        source = next(s for s in batch['sources'] if s['file'] == document.source_name)
        raw = store.get_bytes(document.raw_uri)
        assert hashlib.sha256(raw).hexdigest() == source['upload_sha256'] == document.source_hash
        assert store.exists(document.normalized_uri)
        assert document.parser_name == 'docling'
        assert Path(document.embedding_model).name == 'bge-m3'
        actual_chunks.extend(repo.list_document_chunks(tenant_id=batch['tenant_id'], document_id=document.document_id))
    points, offset = vectors.scroll(env['QDRANT_COLLECTION'], limit=1000, with_payload=True, with_vectors=True,
        scroll_filter=qm.Filter(must=[qm.FieldCondition(key='tenant_id', match=qm.MatchValue(value=batch['tenant_id']))]))
    assert offset is None and len(points) == len(actual_chunks) > 0
    assert {str(point.id) for point in points} == {chunk.chunk_id for chunk in actual_chunks}
    assert all(len(point.vector) == 1024 for point in points)
    if args.data_only:
        from datetime import UTC, datetime
        result = {'status': 'PASS', 'tested_at': datetime.now(UTC).isoformat(),
            'scope': 'read-only stored batch reconciliation; not a new batch execution',
            'documents': len(documents), 'chunks': len(actual_chunks), 'vectors': len(points),
            'raw_hashes_match': True, 'normalized_artifacts_exist': True,
            'chunk_vector_ids_match': True, 'governance': 'draft/restricted, non-retrievable'}
        output = ROOT / '.cache/final-integration/batch-stores.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(f'Stored batch reconciliation PASS: {len(documents)} documents, {len(actual_chunks)} matching chunks/vectors; no ingestion executed.')
        return
    api = read_env('airflow.env')
    tls = ssl.create_default_context(cafile=str(RUNTIME / 'tls/ca.pem'))
    with httpx.Client(base_url='https://localhost:18443', verify=tls, trust_env=False, timeout=60) as client:
        headers = {'Authorization': 'Bearer ' + api['RAG_INGEST_TOKEN']}
        assert client.get('/health/ready').status_code == 200
        source = batch['sources'][0]
        content = (RUNTIME / 'documents' / source['file']).read_bytes()
        repeated = client.post('/v1/rag/upload', headers=headers, data={'tenant_id':batch['tenant_id']},
            files={'file':(source['file'],content,'text/plain')})
        assert repeated.status_code == 200 and repeated.json()['status'] == 'deduplicated'
        assert client.post('/v1/rag/upload', data={'tenant_id':batch['tenant_id']},
            files={'file':('denied.txt',b'not authorized','text/plain')}).status_code == 401
        assert client.post('/v1/rag/upload', headers=headers, data={'tenant_id':'another-tenant'},
            files={'file':('denied.txt',b'wrong tenant','text/plain')}).status_code == 403
        for route in ('/v1/rag/chat', '/internal/train', '/v1/predict', '/v1/agents/run',
                      '/v1/rag/documents/anything/review/approve'):
            assert client.post(route, headers=headers, json={}).status_code == 404
    assert vectors.count(env['QDRANT_COLLECTION'], exact=True).count == len(actual_chunks)
    assert len(rows) == 5

    with httpx.Client(trust_env=False, timeout=20) as client:
        def metric(query):
            response = client.get('http://127.0.0.1:19090/api/v1/query', params={'query':query})
            response.raise_for_status()
            return response.json()['data']['result']

        def value(query, minimum):
            rows = metric(query)
            assert rows and float(rows[0]['value'][1]) >= minimum
            return float(rows[0]['value'][1])

        monitor = {
            'api_scrape_up': retry(lambda: value('up{job="rag-api"}',1)),
            'airflow_scrape_up': retry(lambda: value('up{job="airflow"}',1)),
            'indexed_uploads': retry(lambda: value('sum(medical_ai_rag_ingestion_requests_total{outcome="indexed"})',5)),
            'deduplicated_uploads': retry(lambda: value('sum(medical_ai_rag_ingestion_requests_total{outcome="deduplicated"})',1)),
            'new_chunks': retry(lambda: value('medical_ai_rag_ingestion_chunks_total',len(actual_chunks))),
            # EmptyOperator completes via scheduler fast-path; six Python tasks emit worker counters.
            'airflow_worker_task_successes': retry(lambda: value('airflow_task_successes_total',6)),
            'airflow_scheduler_heartbeats': retry(lambda: value('airflow_scheduler_heartbeats_total',1)),
        }
        def logs(job):
            response = client.get('http://127.0.0.1:13100/loki/api/v1/query_range', params={
                'query':'{job="' + job + '"}', 'limit':5,
                'start':str(int((time.time()-7200)*1e9)), 'end':str(int(time.time()*1e9))})
            response.raise_for_status()
            count = sum(len(row['values']) for row in response.json()['data']['result'])
            assert count > 0
            return count
        monitor['api_log_entries_observed'] = retry(lambda: logs('rag-api'))
        monitor['airflow_log_entries_observed'] = retry(lambda: logs('airflow-task'))

        def traces():
            response = client.get('http://127.0.0.1:13200/api/search',params={
                'tags':'service.name=rag-staging-api http.route=/v1/rag/upload', 'limit':10})
            response.raise_for_status()
            count = len(response.json().get('traces',[]))
            assert count > 0
            return count
        monitor['upload_traces_observed'] = retry(traces)
        credentials = read_env('runtime.env')
        dashboard = client.get('http://127.0.0.1:13301/api/dashboards/uid/rag-airflow-staging',
            auth=('staging-admin',credentials['GRAFANA_PASSWORD']))
        assert dashboard.status_code == 200 and len(dashboard.json()['dashboard']['panels']) == 7
        monitor['grafana_dashboard'] = 'provisioned_and_authenticated'
    result = {'documents':5,'chunks':len(actual_chunks),'vectors':len(points), 'vector_dimensions':1024,
        'parser':'Docling','embedding':'BGE-M3 local pretrained weights',
        'governance':dict(Counter(d.governance.approval_status for d in documents)),
        'all_unapproved_documents_blocked_from_retrieval':True,'raw_object_hashes_verified':5,
        'normalized_objects_verified':5,'deduplication_verified':True,'unauthorized_and_cross_tenant_denied':True,
        'clinical_train_prediction_routes_absent':True,'monitoring':monitor,
        'training_executed':False,'clinical_approved':False,'production_deployed':False}
    evidence = ROOT / 'integration/remediation/evidence/rag-batch-monitoring-results.json'
    evidence.write_text(json.dumps(result, indent=2))
    print(f'Real batch verified: 5 draft documents, {len(actual_chunks)} matching chunks/vectors; monitoring verified.')


if __name__ == '__main__':
    main()
