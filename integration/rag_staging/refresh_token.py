"""Renew only the local staging uploader credential; never grant review/clinical scopes."""
import json
from datetime import UTC, datetime, timedelta

from jose import jwt

from integration.rag_staging.verify import RUNTIME, read_env


def main():
    api, upload = read_env('api.env'), read_env('airflow.env')
    if (api['ENVIRONMENT'] != 'staging' or api['JWT_ISSUER'] != 'medicalcare-rag-staging'
            or upload['RAG_API_ORIGIN'] != 'https://rag.internal'):
        raise RuntimeError('Refusing to issue a token outside the isolated staging issuer')
    tenant = json.loads((RUNTIME / 'batch.json').read_text(encoding='utf-8'))['tenant_id']
    upload['RAG_INGEST_TOKEN'] = jwt.encode({'sub':'staging-batch-uploader', 'tenant_id':tenant,
        'roles':['service'], 'scope':'internal:write rag:read', 'iss':api['JWT_ISSUER'],
        'aud':api['JWT_AUDIENCE'], 'exp':datetime.now(UTC)+timedelta(hours=12)},api['JWT_SECRET'],algorithm='HS256')
    (RUNTIME / 'airflow.env').write_text(''.join(f'{k}={v}\n' for k,v in upload.items()),encoding='utf-8')
    print('Renewed local upload token for 12 hours; no review, promotion or clinical scopes granted.')


if __name__ == '__main__':
    main()
