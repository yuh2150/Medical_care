"""Initialize only the explicitly isolated RAG staging stores; start no business workloads."""
import os
from pathlib import Path

from medical_ai.core.settings import ApplicationSettings
from medical_ai.platform.storage.s3_object_store import S3ObjectStore
from medical_ai.rag.infrastructure.repositories.postgres import PostgresDocumentRepository

ROOT = Path(__file__).resolve().parents[2]
values = dict(line.split('=',1) for line in (ROOT / '.cache/rag-staging/api.env').read_text(encoding='utf-8').splitlines() if '=' in line)
if not values['DATABASE_URL'].endswith('@127.0.0.1:55435/rag_staging') or values['S3_BUCKET'] != 'rag-staging':
    raise RuntimeError('Refusing a non-staging store')
os.environ.update(values)
repository = PostgresDocumentRepository(values['DATABASE_URL'])
repository.create_schema()
store = S3ObjectStore(ApplicationSettings.from_env())
if 'rag-staging' not in [x['Name'] for x in store._client.list_buckets()['Buckets']]:
    store._client.create_bucket(Bucket='rag-staging')
print('Initialized dedicated RAG staging schema and bucket.')
