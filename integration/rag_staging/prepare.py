"""Prepare isolated real-corpus staging; no approvals or model training."""
import hashlib
import json
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from jose import jwt

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / '.cache/rag-staging'
RUNTIME.mkdir(parents=True, exist_ok=True)
if (RUNTIME / 'runtime.env').exists():
    raise SystemExit('RAG staging exists; reuse its credentials and corpus manifest.')
for name in ('documents', 'tls', 'logs'):
    (RUNTIME / name).mkdir(exist_ok=True)
manifest_path = ROOT / 'artifacts/knowledge/v2/manifest.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
rows = [r for r in manifest['records'] if r.get('rights_verified') and r.get('language') == 'en'
        and r.get('text_path') and (ROOT / r['text_path']).is_file()][:5]
assert len(rows) == 5
sources = []
for row in rows:
    text = (ROOT / row['text_path']).read_bytes()
    assert hashlib.sha256(text).hexdigest() == row['text_sha256']
    header = '\n'.join(f'{key}: {row.get(key, "")}' for key in ('title', 'url', 'publisher', 'license_id', 'attribution'))
    content = header.encode() + b'\n\n' + text
    filename = row['source_id'] + '.txt'
    (RUNTIME / 'documents' / filename).write_bytes(content)
    sources.append({'source_id': row['source_id'], 'file': filename, 'source_url': row['url'],
        'rights_verified': True, 'clinical_approval': False, 'original_sha256': row['text_sha256'],
        'upload_sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)})
now = datetime.now(UTC)
ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'MedicalCare RAG staging CA')])
ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name).public_key(ca_key.public_key())
      .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
      .not_valid_after(now + timedelta(days=30)).add_extension(x509.BasicConstraints(ca=True, path_length=0), True)
      .sign(ca_key, hashes.SHA256()))
key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
cert = (x509.CertificateBuilder().subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'rag.internal')]))
        .issuer_name(ca_name).public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=30))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName('rag.internal'), x509.DNSName('localhost')]), False)
        .sign(ca_key, hashes.SHA256()))
(RUNTIME / 'tls/ca.pem').write_bytes(ca.public_bytes(serialization.Encoding.PEM))
(RUNTIME / 'tls/server.pem').write_bytes(cert.public_bytes(serialization.Encoding.PEM))
(RUNTIME / 'tls/server-key.pem').write_bytes(key.private_bytes(serialization.Encoding.PEM,
    serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
password, secret = secrets.token_hex(24), secrets.token_hex(48)
tenant = 'rag-staging-' + secrets.token_hex(4)
values = {'RAG_RUNTIME': RUNTIME.as_posix(), 'RAG_DB_PASSWORD': password,
    'RAG_S3_ACCESS': 'rag-staging', 'RAG_S3_SECRET': secrets.token_hex(32),
    'GRAFANA_PASSWORD': secrets.token_urlsafe(24)}
(RUNTIME / 'runtime.env').write_text(''.join(f'{k}={v}\n' for k,v in values.items()), encoding='utf-8')
api = {'ENVIRONMENT': 'staging', 'PYTHONPATH': str(ROOT / 'src'), 'DEV_AUTH_BYPASS': 'false',
    'API_KEY': secrets.token_urlsafe(32), 'INTERNAL_API_KEY': secrets.token_urlsafe(32), 'JWT_SECRET': secret,
    'JWT_ISSUER': 'medicalcare-rag-staging', 'JWT_AUDIENCE': 'rag-ingestion-staging',
    'DATABASE_URL': f'postgresql+psycopg2://rag_staging:{password}@127.0.0.1:55435/rag_staging',
    'S3_ENDPOINT_URL': 'http://127.0.0.1:59000', 'S3_ACCESS_KEY': values['RAG_S3_ACCESS'],
    'S3_SECRET_KEY': values['RAG_S3_SECRET'], 'S3_BUCKET': 'rag-staging',
    'QDRANT_URL': 'http://127.0.0.1:56335', 'QDRANT_COLLECTION': 'rag_staging',
    'RAG_EMBEDDING_MODEL_PATH': str(ROOT / 'artifacts/models/bge-m3'), 'HF_HUB_OFFLINE': '1',
    'RAG_SYNTHETIC_DEMO_MODE': 'false', 'RAG_KNOWLEDGE_CLASSIFICATION': 'restricted',
    'RAG_OUTBOUND_LLM_POLICY': 'blocked', 'MEDICALCARE_TRAINING_ENABLED': 'false',
    'CARE_CLINICAL_ENABLED': 'false', 'ASSISTANT_CLINICAL_ENABLED': 'false',
    'MODEL_RELEASE_OPERATIONS_ENABLED': 'false', 'AI08_SYNTHETIC_DEMO_ENABLED': 'false',
    'SERVICE_NAME': 'rag-staging-api', 'OTEL_TRACING_ENABLED': 'true',
    'OTEL_EXPORTER_OTLP_ENDPOINT': 'http://127.0.0.1:14317', 'OTEL_EXPORTER_OTLP_INSECURE': 'true',
    'METRICS_ENABLED': 'true', 'TOKENIZERS_PARALLELISM': 'false'}
(RUNTIME / 'api.env').write_text(''.join(f'{k}={v}\n' for k,v in api.items()), encoding='utf-8')
token = jwt.encode({'sub': 'staging-batch-uploader', 'tenant_id': tenant, 'roles': ['service'],
    'scope': 'internal:write rag:read', 'iss': api['JWT_ISSUER'], 'aud': api['JWT_AUDIENCE'],
    'exp': now + timedelta(hours=12)}, secret, algorithm='HS256')
ingest = {'RAG_API_ORIGIN': 'https://rag.internal', 'RAG_INGEST_TOKEN': token,
    'INGEST_DOCUMENTS_DIR': (RUNTIME / 'documents').as_posix(), 'RAG_TLS_DIR': (RUNTIME / 'tls').as_posix(),
    'RAG_API_CA_FILE': '/run/rag-tls/ca.pem'}
(RUNTIME / 'airflow.env').write_text(''.join(f'{k}={v}\n' for k,v in ingest.items()), encoding='utf-8')
(RUNTIME / 'batch.json').write_text(json.dumps({'tenant_id': tenant, 'sources': sources,
    'corpus_manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest()}, indent=2), encoding='utf-8')
print('Prepared five real rights-verified documents and new staging-only credentials; no approval performed.')
