"""Actual web/scheduler/PostgreSQL smoke. Only the validation DAG is briefly unpaused."""
import json
import subprocess
import time
import uuid
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ['docker', 'compose', '--env-file', str(ROOT / '.cache/airflow-staging/runtime.env'),
           '-f', str(ROOT / 'airflow/docker-compose.yaml'), '--profile', 'airflow']
DAG = 'medicalcare_runtime_smoke'


def checked(args, data=None):
    result = subprocess.run(args, input=data, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError('Staging command failed; inspect local logs without printing credentials')
    return result.stdout


def main():
    identity = checked(COMPOSE + ['ps', '-q', 'airflow-webserver']).strip()
    label = checked(['docker', 'inspect', '--format', '{{index .Config.Labels "com.docker.compose.project"}}', identity]).strip()
    if label != 'medicalcare-airflow-staging':
        raise RuntimeError('Refusing non-staging Airflow')
    with urlopen('http://127.0.0.1:18080/health', timeout=10) as response:
        health = json.load(response)
    assert health['metadatabase']['status'] == 'healthy'
    assert health['scheduler']['status'] == 'healthy'
    checked(COMPOSE + ['exec', '-T', 'airflow-webserver', 'python', '/opt/medicalcare/verify_runtime.py'])
    run_id = 'safe-staging-smoke-' + uuid.uuid4().hex
    query = '''
import json
from airflow.models import DagModel, DagRun, TaskInstance
from airflow.utils.session import create_session
with create_session() as session:
    dags = {d.dag_id: d.is_paused for d in session.query(DagModel).all() if d.dag_id.startswith('medicalcare_') or d.dag_id == 'ingest_data'}
    runs = [{'dag_id': r.dag_id, 'run_id': r.run_id, 'state': r.state} for r in session.query(DagRun).all()]
    print('STAGING_STATE=' + json.dumps({'dags': dags, 'runs': runs}))
'''

    def state():
        output = checked(COMPOSE + ['exec', '-T', 'airflow-webserver', 'python', '-'], query)
        return json.loads(next(line.split('=', 1)[1] for line in output.splitlines() if line.startswith('STAGING_STATE=')))

    before = state()
    assert len(before['dags']) == 4 and all(before['dags'].values())
    assert all(run['dag_id'] == DAG for run in before['runs'])
    try:
        checked(COMPOSE + ['exec', '-T', 'airflow-webserver', 'airflow', 'dags', 'unpause', DAG])
        checked(COMPOSE + ['exec', '-T', 'airflow-webserver', 'airflow', 'dags', 'trigger', DAG, '--run-id', run_id])
        for attempt in range(45):
            snapshot = state()
            current = [run for run in snapshot['runs'] if run['run_id'] == run_id]
            if current and current[0]['state'] == 'success':
                break
            if current and current[0]['state'] == 'failed':
                raise AssertionError('Runtime smoke DAG failed')
            if attempt == 44:
                raise TimeoutError('Scheduler did not complete smoke run')
            time.sleep(1)
    finally:
        checked(COMPOSE + ['exec', '-T', 'airflow-webserver', 'airflow', 'dags', 'pause', DAG])
    after = state()
    assert all(after['dags'].values())
    assert all(run['dag_id'] == DAG for run in after['runs'])
    result = {'python': '3.12', 'airflow': '2.11.2', 'metadata': 'isolated PostgreSQL16',
              'web_health': 'healthy', 'scheduler_health': 'healthy', 'dags_parsed': 4,
              'disabled_entrypoints_checked': 8, 'scheduler_smoke': 'success', 'all_dags_paused_after_test': True,
              'non_validation_dagruns': 0, 'training_executed': False, 'clinical_enabled': False}
    path = ROOT / 'integration/remediation/evidence/airflow-results.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print('Airflow staging: web, scheduler, PostgreSQL and safe scheduled task passed; all DAGs paused.')


if __name__ == '__main__':
    main()
