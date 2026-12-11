"""Trigger a real Airflow ingest run with no train/review/promotion actions."""
import json
import subprocess
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / '.cache/rag-staging'
COMPOSE = ['docker', 'compose', '--env-file', str(ROOT / '.cache/airflow-staging/runtime.env'),
    '--env-file', str(RUNTIME / 'airflow.env'), '-f', str(ROOT / 'airflow/docker-compose.yaml'),
    '-f', str(ROOT / 'airflow/ingestion.override.yaml'), '-f', str(ROOT / 'integration/rag_staging/airflow.override.yaml'),
    '--profile', 'airflow']


def checked(args, code=None):
    result = subprocess.run(args, input=code, capture_output=True, text=True, encoding='utf-8', check=False)
    if result.returncode:
        raise RuntimeError('Staging Airflow command failed; inspect authorized task logs')
    return result.stdout


def db(code):
    return checked(COMPOSE + ['exec', '-T', 'airflow-webserver', 'python', '-'], code)


def main():
    identity = checked(COMPOSE + ['ps', '-q', 'airflow-scheduler']).strip()
    label = checked(['docker', 'inspect', '--format', '{{index .Config.Labels "com.docker.compose.project"}}', identity]).strip()
    if label != 'medicalcare-airflow-staging':
        raise RuntimeError('Refusing non-staging scheduler')
    flags = checked(COMPOSE + ['exec', '-T', 'airflow-scheduler', 'python', '-c',
        "import os; assert os.environ['MEDICALCARE_TRAINING_ENABLED']=='false'; assert os.environ['MEDICALCARE_RAG_INGESTION_ENABLED']=='true'; print('gates-ok')"])
    assert 'gates-ok' in flags
    batch = json.loads((RUNTIME / 'batch.json').read_text(encoding='utf-8'))
    run_id = 'real-corpus-staging-' + uuid.uuid4().hex
    conf = {'tenant_id': batch['tenant_id'], 'dataset_folder': '/opt/airflow/data', 'dataset_name': 'documents'}
    code = """
from airflow.models import DagModel, DagRun
from airflow.utils.session import create_session
from airflow.api.common.trigger_dag import trigger_dag
with create_session() as session:
    models = {d.dag_id:d for d in session.query(DagModel).all()}
    assert models['medicalcare_training_pipeline'].is_paused
    assert models['medicalcare_training_orchestrator_wrapper'].is_paused
    assert not session.query(DagRun).filter(DagRun.dag_id.in_(['medicalcare_training_pipeline','medicalcare_training_orchestrator_wrapper'])).count()
    models['ingest_data'].is_paused = False
trigger_dag(dag_id='ingest_data', run_id=RUN_ID, conf=CONF)
print('Triggered only ingest_data')
""".replace('RUN_ID', repr(run_id)).replace('CONF', repr(conf))
    db(code)
    (RUNTIME / 'batch-run.json').write_text(json.dumps({'dag_id':'ingest_data','run_id':run_id,'conf':conf}, indent=2))
    last = None
    try:
        for attempt in range(300):
            output = db("""
import json
from airflow.models import DagRun, TaskInstance
from airflow.utils.session import create_session
with create_session() as session:
    run=session.query(DagRun).filter_by(dag_id='ingest_data',run_id=RUN_ID).one()
    tasks={t.task_id:t.state for t in session.query(TaskInstance).filter_by(dag_id='ingest_data',run_id=RUN_ID).all()}
    print('STATE='+json.dumps({'state':run.state,'tasks':tasks}))
""".replace('RUN_ID', repr(run_id)))
            snapshot = json.loads(next(line[6:] for line in output.splitlines() if line.startswith('STATE=')))
            if snapshot != last:
                print(json.dumps(snapshot), flush=True)
                last = snapshot
            if snapshot['state'] == 'success':
                (RUNTIME / 'airflow-batch-results.json').write_text(json.dumps({'run_id':run_id, **snapshot,
                    'training_executed':False,'clinical_approved':False}, indent=2))
                break
            if snapshot['state'] == 'failed':
                raise RuntimeError('Ingestion DAG failed; reconcile partial receipts before retry')
            if attempt == 299:
                raise TimeoutError('Staging batch did not finish within the operator deadline')
            time.sleep(2)
    finally:
        db("from airflow.models import DagModel\nfrom airflow.utils.session import create_session\nwith create_session() as s:\n s.query(DagModel).filter_by(dag_id='ingest_data').one().is_paused=True\n")
    print('Real RAG batch completed; ingest_data paused, training unchanged.')


if __name__ == '__main__':
    main()
