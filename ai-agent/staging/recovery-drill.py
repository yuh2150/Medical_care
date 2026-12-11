"""Exercise actual PostgreSQL/S3/Qdrant recovery with synthetic data only."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / '.cache/care-staging'
COMPOSE = ['docker', 'compose', '--env-file', str(RUNTIME / 'runtime.env'), '-f',
           str(ROOT / 'ai-agent/staging/recovery-compose.yml')]


def run(args, data=None):
    result = subprocess.run(args, input=data, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError('Isolated recovery command failed; no diagnostics printed')
    return result.stdout


def main():
    env = dict(line.split('=', 1) for line in (RUNTIME / 'runtime.env').read_text().splitlines() if '=' in line)
    os.environ.update(S3_ENDPOINT_URL='http://127.0.0.1:19090', S3_ACCESS_KEY='recovery-drill',
                      S3_SECRET_KEY=env['STAGING_ACCESS_SECRET'], S3_BUCKET='source',
                      QDRANT_URL='http://127.0.0.1:16333', QDRANT_COLLECTION='medical-ai-rag',
                      DATABASE_URL='postgresql://postgres@recovery-drill/source', RECOVERY_ENVIRONMENT='recovery')
    spec = importlib.util.spec_from_file_location('recovery', ROOT / 'scripts/rag_backup_restore.py')
    recovery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recovery)
    container = run(COMPOSE + ['ps', '-q', 'postgres']).decode().strip()
    label = run(['docker', 'inspect', '--format', '{{index .Config.Labels "com.docker.compose.project"}}', container]).decode().strip()
    if label != 'medicalcare-recovery-drill':
        raise RuntimeError('Refusing non-drill target')

    def pg(command, *args):
        database = 'target' if os.environ['DATABASE_URL'].endswith('/target') else 'source'
        prefix = COMPOSE + ['exec', '-T', 'postgres', command, '-U', 'postgres']
        if command == 'pg_dump':
            output = Path(args[-1])
            output.write_bytes(run(prefix + ['-Fc', '-d', database]))
            return ''
        if command == 'pg_restore':
            return run(prefix + ['--exit-on-error', '--single-transaction', '--no-owner', '--no-acl', '-d', database],
                       Path(args[-1]).read_bytes()).decode().strip()
        return run(prefix + ['-d', database, *args]).decode().strip()

    # Transport adapter only: the dump, restore and database effects are real PostgreSQL processes.
    recovery.pg = pg
    for attempt in range(40):
        try:
            s3, source, bucket, collection = recovery.clients()
            s3.list_buckets()
            source.get_collections()
            break
        except Exception:
            if attempt == 39:
                raise
            time.sleep(0.5)
    for bucket in ('source', 'target'):
        s3.create_bucket(Bucket=bucket)
    pg('psql', '-v', 'ON_ERROR_STOP=1', '-c',
       "CREATE TABLE documents(id text PRIMARY KEY, object_key text, vector_id bigint); "
       "INSERT INTO documents VALUES ('synthetic-document','a/b',1)")
    pg('psql', '-v', 'ON_ERROR_STOP=1', '-c', 'CREATE DATABASE target')
    for key, data in [('a/b', b'synthetic-first'), ('a__b', b'synthetic-second')]:
        s3.put_object(Bucket='source', Key=key, Body=data, Metadata={'scope': 'synthetic'})
    from qdrant_client import QdrantClient
    from qdrant_client import models as qm
    source.create_collection(collection, vectors_config={'dense': qm.VectorParams(size=3, distance=qm.Distance.DOT)})
    source.upsert(collection, points=[qm.PointStruct(id=1, vector={'dense': [1., 2., 3.]},
                  payload={'document_id': 'synthetic-document', 'tenant_id': 'synthetic'})], wait=True)
    backup = RUNTIME / ('recovery-' + uuid.uuid4().hex)
    recovery.backup_all(backup, writers_paused=True)
    os.environ.update(S3_BUCKET='target', QDRANT_URL='http://127.0.0.1:16334',
                      DATABASE_URL='postgresql://postgres@recovery-drill/target')
    recovery.restore_all(backup, allow_restore=True, writers_paused=True)
    assert pg('psql', '-At', '-c', 'SELECT id || object_key || vector_id FROM documents') == 'synthetic-documenta/b1'
    for key, data in [('a/b', b'synthetic-first'), ('a__b', b'synthetic-second')]:
        response = s3.get_object(Bucket='target', Key=key)
        assert response['Body'].read() == data
        assert response['Metadata'] == {'scope': 'synthetic'}
        response['Body'].close()
    target = QdrantClient(url=os.environ['QDRANT_URL'])
    point = target.retrieve(collection, ids=[1], with_vectors=True)[0]
    assert point.vector == {'dense': [1., 2., 3.]}
    assert point.payload['document_id'] == 'synthetic-document'
    assert target.get_collection(collection).config.params.vectors['dense'].distance == qm.Distance.DOT
    try:
        recovery.restore_all(backup, allow_restore=True, writers_paused=True)
        raise AssertionError('Nonempty restore target was accepted')
    except RuntimeError as exc:
        assert 'empty' in str(exc)
    (RUNTIME / 'recovery-results.json').write_text(json.dumps({
        'passed': 6, 'real_stores': ['PostgreSQL16', 'MinIO', 'Qdrant1.13.6'], 'synthetic_data_only': True,
        'checks': ['SQL rows', 'collision-safe S3 keys', 'object metadata', 'named vectors and DOT distance',
                   'cross-store document identity', 'nonempty restore rejected']}, indent=2))
    print('Recovery drill: 6 checks passed on isolated real stores.')


if __name__ == '__main__':
    main()
