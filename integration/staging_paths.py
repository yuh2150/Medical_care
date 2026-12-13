"""Rebind ignored staging filesystem paths after a checkout is moved.

Preserve credentials and service URLs. Only documented path keys are changed;
never regenerate TLS material, volumes, model artifacts or dataset manifests.
"""
from pathlib import Path

PATH_KEYS = {
    'STAGING_RUNTIME_DIR': '.cache/care-staging',
    'RAG_RUNTIME': '.cache/rag-staging',
    'AIRFLOW_RUNTIME': '.cache/airflow-staging',
    'RAG_DEMO_RUNTIME_DIR': '.cache/litellm-staging',
    'INGEST_DOCUMENTS_DIR': '.cache/rag-staging/documents',
    'RAG_TLS_DIR': '.cache/rag-staging/tls',
    'PYTHONPATH': 'src',
    'RAG_EMBEDDING_MODEL_PATH': 'artifacts/models/bge-m3',
}


def normalize_staging_paths(root: Path) -> int:
    changed = 0
    for folder in ('care-staging', 'rag-staging', 'airflow-staging', 'litellm-staging'):
        for path in (root / '.cache' / folder).glob('*.env'):
            lines = path.read_text(encoding='utf-8-sig').splitlines()
            updated = []
            for line in lines:
                key, sep, value = line.partition('=')
                relative = PATH_KEYS.get(key)
                if sep and relative and value and not value.startswith('/'):
                    normalized = (root / relative).as_posix()
                    # Keep container paths such as /run/rag-tls/ca.pem untouched.
                    if value.strip('"\'') != normalized:
                        line = key + '=' + normalized
                        changed += 1
                updated.append(line)
            if updated != lines:
                path.write_text('\n'.join(updated) + '\n', encoding='utf-8')
    return changed


if __name__ == '__main__':
    print(f'Rebound {normalize_staging_paths(Path(__file__).resolve().parents[1])} staging filesystem paths; credentials preserved.')
