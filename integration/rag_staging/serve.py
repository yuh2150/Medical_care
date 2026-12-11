"""Local operator entry point; secrets are read from ignored files, never command-line arguments."""
import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[2]

if __name__ == '__main__':
    values = dict(line.split('=', 1) for line in (ROOT / '.cache/rag-staging/api.env').read_text(encoding='utf-8').splitlines() if '=' in line)
    os.environ.update(values)
    sys.path.insert(0, str(ROOT / 'src'))
    uvicorn.run('medical_ai.bootstrap.rag_ingestion:create_app', factory=True,
                host='127.0.0.1', port=18800, access_log=False, log_config=None)
