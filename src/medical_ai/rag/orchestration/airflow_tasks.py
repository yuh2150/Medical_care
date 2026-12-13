"""Thin Airflow orchestration through the authenticated canonical RAG HTTP contract.

No model/store clients are imported in the scheduler. Receipts contain no token or document body.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from medical_ai.orchestration.airflow.safety import require_ingestion_enabled


def resolve_ingestion_request(params: dict[str, Any] | None) -> dict[str, Any]:
    params = params or {}
    allowed = Path(os.getenv('MEDICALCARE_INGEST_ROOT', '/opt/airflow/data')).resolve()
    folder = Path(params.get('dataset_folder', str(allowed))).resolve()
    root = (folder / str(params.get('dataset_name', 'documents'))).resolve()
    if not root.is_relative_to(allowed):
        raise ValueError('Dataset must remain under the configured ingestion root')
    tenant = str(params.get('tenant_id', '')).strip()
    if not tenant or len(tenant) > 64:
        raise ValueError('Explicit bounded tenant_id is required')
    return {'dataset_folder': str(root.parent), 'dataset_name': root.name, 'tenant_id': tenant}


def resolve_source_task(request_payload: dict[str, Any]) -> dict[str, Any]:
    require_ingestion_enabled()
    request_payload = resolve_ingestion_request(request_payload)
    root = Path(request_payload['dataset_folder']) / request_payload['dataset_name']
    if not root.is_dir():
        raise ValueError('Dataset directory does not exist')
    files = []
    for path in sorted(root.rglob('*')):
        if path.is_file() and path.suffix.lower() in {'.txt', '.pdf', '.docx'}:
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError('Document escapes dataset directory')
            if path.stat().st_size > 20 * 1024 * 1024:
                raise ValueError('Document exceeds the canonical 20MiB limit')
            files.append(str(path))
            if len(files) > 100:
                raise ValueError('Batch exceeds 100 documents; split the dataset')
    return {'source_files': files, 'started_at_utc': datetime.now(tz=UTC).isoformat()}


def parse_chunk_task(request_payload: dict[str, Any], source_payload: dict[str, Any]) -> dict[str, Any]:
    # Validation/parsing/chunking stay in the API after raw storage.
    return {'source_files': source_payload['source_files']}


def index_task(request_payload: dict[str, Any], parse_payload: dict[str, Any]) -> dict[str, Any]:
    require_ingestion_enabled()
    import requests
    request_payload = resolve_ingestion_request(request_payload)
    root = Path(request_payload['dataset_folder']) / request_payload['dataset_name']
    origin = os.environ.get('RAG_API_ORIGIN', '').rstrip('/')
    parsed = urlparse(origin)
    token = os.environ.get('RAG_INGEST_TOKEN', '')
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or parsed.path not in {'', '/'}):
        raise ValueError('Explicit HTTPS RAG_API_ORIGIN is required')
    if not token:
        raise ValueError('RAG_INGEST_TOKEN is required')
    files = parse_payload['source_files']
    if len(files) > 100:
        raise ValueError('Batch exceeds 100 documents')
    mime_types = {'.txt': 'text/plain', '.pdf': 'application/pdf',
                  '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'}
    documents = []
    with requests.Session() as session:
        session.trust_env = False
        for raw_path in files:
            path = Path(raw_path)
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or path.suffix.lower() not in mime_types:
                raise ValueError('Invalid source document')
            with path.open('rb') as source:
                content = source.read(20 * 1024 * 1024 + 1)
            if not content or len(content) > 20 * 1024 * 1024:
                raise ValueError('Invalid source document size')
            try:
                response = session.post(origin + '/v1/rag/upload', headers={'Authorization': 'Bearer ' + token},
                    data={'tenant_id': request_payload['tenant_id']},
                    files={'file': (path.name, content, mime_types[path.suffix.lower()])},
                    verify=os.getenv('RAG_API_CA_FILE') or True, timeout=(5, 120))
                if not response.ok:
                    raise RuntimeError('Canonical RAG upload rejected; response body withheld')
                receipt = response.json()
            except requests.RequestException:
                raise RuntimeError('Canonical RAG upload unavailable; retry uses API content deduplication') from None
            if not isinstance(receipt.get('document_id'), str) or receipt.get('status') not in {'prepared', 'indexed', 'deduplicated'}:
                raise RuntimeError('Invalid canonical RAG receipt')
            documents.append({'document_id': receipt['document_id'], 'status': receipt['status']})
    return {'documents': documents}


def persist_summary_task(request_payload: dict[str, Any], source_payload: dict[str, Any],
                         parse_payload: dict[str, Any], index_payload: dict[str, Any]) -> dict[str, Any]:
    return {'status': 'uploaded_requires_governance_review', 'tenant_id': request_payload['tenant_id'],
            'total_documents': len(source_payload['source_files']), 'documents': index_payload['documents'],
            'clinical_approval_performed': False}


def emit_summary_metrics(summary_payload: dict[str, Any]) -> dict[str, Any]:
    return summary_payload
