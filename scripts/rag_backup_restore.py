"""Quiesced RAG backup. Restore only into empty, explicitly designated recovery stores."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlparse


def required(name):
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f'{name} must be explicitly configured')
    return value


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def pg(command, *args):
    parsed = urlparse(required('DATABASE_URL').replace('postgresql+psycopg2:', 'postgresql:'))
    if parsed.scheme not in {'postgresql', 'postgres'} or not parsed.hostname or not parsed.path.strip('/'):
        raise RuntimeError('Invalid PostgreSQL connection configuration')
    env = {**os.environ, 'PGHOST': parsed.hostname, 'PGPORT': str(parsed.port or 5432),
           'PGUSER': unquote(parsed.username or ''), 'PGPASSWORD': unquote(parsed.password or ''),
           'PGDATABASE': unquote(parsed.path.strip('/'))}
    for key, value in parse_qsl(parsed.query):
        if key not in {'sslmode', 'sslrootcert', 'sslcert', 'sslkey', 'connect_timeout'}:
            raise RuntimeError('Unsupported PostgreSQL connection parameter')
        env['PG' + key.upper()] = value
    result = subprocess.run([os.getenv(command.upper().replace('-', '_') + '_BIN', command), *args],
                            env=env, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f'{command} failed; server diagnostics withheld to protect credentials')
    return result.stdout.decode().strip()


def clients():
    import boto3
    from qdrant_client import QdrantClient
    s3 = boto3.client('s3', endpoint_url=required('S3_ENDPOINT_URL'),
                      aws_access_key_id=required('S3_ACCESS_KEY'), aws_secret_access_key=required('S3_SECRET_KEY'),
                      region_name=os.getenv('S3_REGION', 'us-east-1'))
    qdrant = QdrantClient(url=required('QDRANT_URL'), api_key=os.getenv('QDRANT_API_KEY'))
    return s3, qdrant, required('S3_BUCKET'), required('QDRANT_COLLECTION')


def backup_all(out_dir: Path, *, writers_paused=False, all_collections=False):
    if not writers_paused:
        raise RuntimeError('Stop all writers first; --writers-paused is required')
    s3, qdrant, bucket, base = clients()
    out_dir.mkdir(parents=True, exist_ok=False)
    pg('pg_dump', '--format=custom', '--file', str(out_dir / 'postgres.dump'))
    objects, collections = [], []
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket):
        for item in page.get('Contents', []):
            key = item['Key']
            filename = 'object-' + hashlib.sha256(key.encode()).hexdigest()
            response = s3.get_object(Bucket=bucket, Key=key)
            with (out_dir / filename).open('wb') as target:
                for block in response['Body'].iter_chunks(chunk_size=1024 * 1024):
                    target.write(block)
            response['Body'].close()
            objects.append({'key': key, 'file': filename, 'content_type': response.get('ContentType'),
                            'metadata': response.get('Metadata', {})})
    for collection in qdrant.get_collections().collections:
        if not all_collections and collection.name != base:
            continue
        info = qdrant.get_collection(collection.name)
        filename = 'collection-' + hashlib.sha256(collection.name.encode()).hexdigest() + '.jsonl'
        offset = None
        with (out_dir / filename).open('w', encoding='utf-8') as target:
            while True:
                points, offset = qdrant.scroll(collection.name, offset=offset, limit=256,
                                               with_payload=True, with_vectors=True)
                for point in points:
                    target.write(point.model_dump_json() + '\n')
                if offset is None:
                    break
        collections.append({'name': collection.name, 'file': filename,
                            'params': info.config.params.model_dump(mode='json'),
                            'payload_schema': {k: v.model_dump(mode='json') for k, v in info.payload_schema.items()}})
    manifest = {'version': 2, 'writers_paused': True, 'objects': objects, 'collections': collections,
                'sha256': {p.name: digest(p) for p in out_dir.iterdir() if p.is_file()}}
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


def validate_backup(in_dir):
    manifest = json.loads((in_dir / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('version') != 2 or manifest.get('writers_paused') is not True:
        raise RuntimeError('Unsupported or inconsistent backup')
    expected = {'postgres.dump'} | {o['file'] for o in manifest['objects']} | {c['file'] for c in manifest['collections']}
    if set(manifest['sha256']) != expected:
        raise RuntimeError('Incomplete backup manifest')
    for filename, checksum in manifest['sha256'].items():
        path = in_dir / filename
        if Path(filename).name != filename or '/' in filename or '\\' in filename or path.is_symlink():
            raise RuntimeError('Unsafe backup path')
        if not path.is_file() or digest(path) != checksum:
            raise RuntimeError('Backup checksum mismatch')
    return manifest


def restore_all(in_dir: Path, *, allow_restore=False, writers_paused=False):
    if not allow_restore or not writers_paused or os.getenv('RECOVERY_ENVIRONMENT') not in {'staging', 'recovery'}:
        raise RuntimeError('Restore requires non-production RECOVERY_ENVIRONMENT, --allow-restore and --writers-paused')
    manifest = validate_backup(in_dir)
    s3, qdrant, bucket, _ = clients()
    if s3.list_objects_v2(Bucket=bucket, MaxKeys=1).get('KeyCount', 0):
        raise RuntimeError('Destination bucket must be empty')
    if qdrant.get_collections().collections:
        raise RuntimeError('Destination Qdrant must be empty')
    tables = pg('psql', '-X', '-A', '-t', '-v', 'ON_ERROR_STOP=1', '-c',
                "SELECT count(*) FROM pg_tables WHERE schemaname NOT IN ('pg_catalog','information_schema')")
    if tables != '0':
        raise RuntimeError('Destination database must be empty')
    from qdrant_client import models as qm
    database = unquote(urlparse(required('DATABASE_URL')).path.strip('/'))
    pg('pg_restore', '--exit-on-error', '--single-transaction', '--no-owner', '--no-acl',
       '--dbname', database, str(in_dir / 'postgres.dump'))
    for item in manifest['objects']:
        with (in_dir / item['file']).open('rb') as body:
            s3.put_object(Bucket=bucket, Key=item['key'], Body=body,
                          ContentType=item['content_type'] or 'application/octet-stream', Metadata=item['metadata'])
    for item in manifest['collections']:
        vectors = item['params']['vectors']
        config = None if vectors is None else (
            qm.VectorParams(**vectors) if isinstance(vectors.get('size'), int)
            else {k: qm.VectorParams(**v) for k, v in vectors.items()})
        sparse = {k: qm.SparseVectorParams(**v) for k, v in (item['params'].get('sparse_vectors') or {}).items()}
        qdrant.create_collection(item['name'], vectors_config=config, sparse_vectors_config=sparse or None)
        batch = []
        with (in_dir / item['file']).open(encoding='utf-8') as source:
            for line in source:
                point = json.loads(line)
                batch.append(qm.PointStruct(id=point['id'], vector=point['vector'], payload=point.get('payload')))
                if len(batch) == 256:
                    qdrant.upsert(item['name'], points=batch, wait=True)
                    batch = []
        if batch:
            qdrant.upsert(item['name'], points=batch, wait=True)
        for field, schema in item['payload_schema'].items():
            qdrant.create_payload_index(item['name'], field_name=field,
                                        field_schema=schema.get('params') or schema['data_type'], wait=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    backup = sub.add_parser('backup')
    backup.add_argument('--out', type=Path, required=True)
    backup.add_argument('--all-qdrant-collections', action='store_true')
    backup.add_argument('--writers-paused', action='store_true')
    restore = sub.add_parser('restore')
    restore.add_argument('--in', dest='in_dir', type=Path, required=True)
    restore.add_argument('--allow-restore', action='store_true')
    restore.add_argument('--writers-paused', action='store_true')
    args = parser.parse_args()
    if args.cmd == 'backup':
        backup_all(args.out, writers_paused=args.writers_paused, all_collections=args.all_qdrant_collections)
    else:
        restore_all(args.in_dir, allow_restore=args.allow_restore, writers_paused=args.writers_paused)


if __name__ == '__main__':
    main()
