import os
import sys
from pathlib import Path

import pytest

from medical_ai.rag.orchestration.airflow_tasks import index_task, resolve_ingestion_request, resolve_source_task
from src.airflow_tasks import orchestrator_tasks, tasks


@pytest.mark.parametrize('call', [tasks.run_data_ingestion, tasks.run_data_validation,
    tasks.run_data_transformation, tasks.run_model_training, tasks.run_model_evaluation,
    orchestrator_tasks.run_training_orchestrator])
def test_training_is_blocked_before_any_component_initialization(monkeypatch, call):
    monkeypatch.delenv('MEDICALCARE_TRAINING_ENABLED', raising=False)
    monkeypatch.setattr(tasks, '_load_mlflow_tracking_uri', lambda: pytest.fail('Business stage was started'))
    with pytest.raises(RuntimeError, match='disabled'):
        call()


def test_ingestion_is_blocked_before_files_or_network(monkeypatch):
    monkeypatch.delenv('MEDICALCARE_RAG_INGESTION_ENABLED', raising=False)
    with pytest.raises(RuntimeError, match='disabled'):
        index_task({}, {'source_files': []})
    with pytest.raises(RuntimeError, match='disabled'):
        resolve_source_task({})


def test_dataset_cannot_escape_root(monkeypatch, tmp_path):
    monkeypatch.setenv('MEDICALCARE_INGEST_ROOT', str(tmp_path))
    with pytest.raises(ValueError, match='remain under'):
        resolve_ingestion_request({'dataset_folder': str(tmp_path), 'dataset_name': '../outside', 'tenant_id': 'test'})
    with pytest.raises(ValueError, match='tenant_id'):
        resolve_ingestion_request({'dataset_folder': str(tmp_path), 'dataset_name': 'documents'})


def test_enabled_ingestion_still_enforces_file_boundary(monkeypatch, tmp_path):
    monkeypatch.setenv('MEDICALCARE_RAG_INGESTION_ENABLED', 'true')  # Isolated unit fixture only.
    monkeypatch.setenv('MEDICALCARE_INGEST_ROOT', str(tmp_path))
    monkeypatch.setenv('RAG_API_ORIGIN', 'https://rag.example.invalid')
    monkeypatch.setenv('RAG_INGEST_TOKEN', 'synthetic-token-never-sent')
    with pytest.raises(ValueError, match='Invalid source'):
        index_task({'dataset_folder': str(tmp_path), 'dataset_name': 'documents', 'tenant_id': 'test'},
                   {'source_files': [str(tmp_path / 'outside.txt')]})


def test_runtime_config_root_is_repository():
    from src.airflow_tasks.config import REPO_ROOT
    assert (REPO_ROOT / 'configs/airflow/base.yaml').is_file()


def test_ingestion_uses_authenticated_canonical_upload_and_only_returns_receipt(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import requests

    monkeypatch.setenv('MEDICALCARE_RAG_INGESTION_ENABLED', 'true')
    monkeypatch.setenv('MEDICALCARE_INGEST_ROOT', str(tmp_path))
    monkeypatch.setenv('RAG_API_ORIGIN', 'https://rag.example.invalid')
    monkeypatch.setenv('RAG_INGEST_TOKEN', 'synthetic-token-never-sent')
    folder = tmp_path / 'documents'
    folder.mkdir()
    path = folder / 'synthetic.txt'
    path.write_text('Synthetic fixture without clinical facts')
    calls = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def post(self, url, **kwargs):
            calls.append((url, kwargs))
            assert self.trust_env is False
            return SimpleNamespace(ok=True, json=lambda: {'document_id': 'synthetic-id', 'status': 'prepared'})

    monkeypatch.setattr(requests, 'Session', Session)
    result = index_task({'dataset_folder': str(tmp_path), 'dataset_name': 'documents', 'tenant_id': 'synthetic'},
                        {'source_files': [str(path)]})
    assert result == {'documents': [{'document_id': 'synthetic-id', 'status': 'prepared'}]}
    assert calls[0][0] == 'https://rag.example.invalid/v1/rag/upload'
    assert calls[0][1]['headers']['Authorization'] == 'Bearer synthetic-token-never-sent'
    assert calls[0][1]['data'] == {'tenant_id': 'synthetic'}
    assert calls[0][1]['files']['file'][2] == 'text/plain'
    assert calls[0][1]['verify'] is True
    assert 'token' not in str(result)


def test_safety_module_has_no_ml_imports_in_fresh_process():
    import subprocess
    result = subprocess.run([sys.executable, '-c',
        "import sys; from src.airflow_tasks import tasks; assert 'torch' not in sys.modules; assert 'mlflow' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, check=False,
        env={**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[2] / 'src')
             + os.pathsep + str(Path(__file__).resolve().parents[2])})
    assert result.returncode == 0
