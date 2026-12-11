"""Record the final safe Airflow state after batch completion."""
import json

from integration.rag_staging.run_batch import COMPOSE, ROOT, checked, db


def main():
    output = checked(COMPOSE + ['exec', '-T', 'airflow-scheduler', 'python', '-c',
        "import json,os; print(json.dumps({'training':os.environ['MEDICALCARE_TRAINING_ENABLED'],'ingestion':os.environ['MEDICALCARE_RAG_INGESTION_ENABLED'],'upload_token_present':bool(os.environ.get('RAG_INGEST_TOKEN'))}))"])
    flags = json.loads(output.strip().splitlines()[-1])
    assert flags == {'training':'false','ingestion':'false','upload_token_present':False}
    output = db("""
import json
from airflow.models import DagModel, DagRun
from airflow.utils.session import create_session
with create_session() as s:
    dags={d.dag_id:d.is_paused for d in s.query(DagModel).all() if d.dag_id in ['ingest_data','medicalcare_training_pipeline','medicalcare_training_orchestrator_wrapper','medicalcare_runtime_smoke']}
    trained=s.query(DagRun).filter(DagRun.dag_id.in_(['medicalcare_training_pipeline','medicalcare_training_orchestrator_wrapper'])).count()
    print('FINAL='+json.dumps({'dags':dags,'training_dagruns':trained}))
""")
    state = json.loads(next(line[6:] for line in output.splitlines() if line.startswith('FINAL=')))
    assert len(state['dags']) == 4 and all(state['dags'].values()) and state['training_dagruns'] == 0
    path = ROOT / 'integration/remediation/evidence/rag-batch-monitoring-results.json'
    result = json.loads(path.read_text())
    result['final_airflow_state'] = {'all_dags_paused':True,'training_dagruns':0,
        'training_enabled':False,'ingestion_enabled':False,'upload_token_removed_from_scheduler':True}
    path.write_text(json.dumps(result,indent=2))
    print('Final Airflow gates, pause state and absence of training runs verified.')


if __name__ == '__main__':
    main()
