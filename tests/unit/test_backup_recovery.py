import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('backup', Path(__file__).resolve().parents[2] / 'scripts/rag_backup_restore.py')
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)


def manifest(tmp_path):
    dump = tmp_path / 'postgres.dump'
    dump.write_bytes(b'synthetic dump')
    data = {'version': 2, 'writers_paused': True, 'objects': [], 'collections': [],
            'sha256': {'postgres.dump': backup.digest(dump)}}
    (tmp_path / 'manifest.json').write_text(json.dumps(data))
    return data


def test_backup_requires_quiesced_writers_before_connecting(tmp_path):
    with pytest.raises(RuntimeError, match='Stop all writers'):
        backup.backup_all(tmp_path)


def test_restore_cannot_target_production(monkeypatch, tmp_path):
    monkeypatch.setenv('RECOVERY_ENVIRONMENT', 'production')
    with pytest.raises(RuntimeError, match='non-production'):
        backup.restore_all(tmp_path, allow_restore=True, writers_paused=True)


def test_corrupt_backup_is_rejected_before_connecting(monkeypatch, tmp_path):
    manifest(tmp_path)
    (tmp_path / 'postgres.dump').write_bytes(b'corrupt')
    monkeypatch.setenv('RECOVERY_ENVIRONMENT', 'recovery')
    monkeypatch.setattr(backup, 'clients', lambda: pytest.fail('Must validate before connecting'))
    with pytest.raises(RuntimeError, match='checksum'):
        backup.restore_all(tmp_path, allow_restore=True, writers_paused=True)


def test_manifest_cannot_escape_backup_directory(tmp_path):
    data = manifest(tmp_path)
    data['objects'] = [{'file': '../outside', 'key': 'synthetic'}]
    data['sha256']['../outside'] = 'invalid'
    (tmp_path / 'manifest.json').write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match='Unsafe'):
        backup.validate_backup(tmp_path)


def test_database_password_never_enters_process_arguments(monkeypatch):
    from types import SimpleNamespace
    captured = {}

    def run(args, **kwargs):
        captured.update(args=args, **kwargs)
        return SimpleNamespace(returncode=0, stdout=b'0')

    monkeypatch.setenv('DATABASE_URL', 'postgresql://recovery:secret-test-value@localhost:5555/synthetic?sslmode=require')
    monkeypatch.setattr(backup.subprocess, 'run', run)
    assert backup.pg('psql', '-At') == '0'
    assert 'secret-test-value' not in str(captured['args'])
    assert captured['env']['PGPASSWORD'] == 'secret-test-value'
    assert captured['env']['PGSSLMODE'] == 'require'
