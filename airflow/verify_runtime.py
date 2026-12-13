"""Run in the pinned image. Only the benign runtime DAG is executed."""
import json
import os
import sys

from airflow.models import DagBag
from airflow.serialization.serialized_objects import SerializedDAG

import airflow
from medical_ai.orchestration.airflow import orchestrator_tasks, tasks
from medical_ai.rag.orchestration.airflow_tasks import index_task, resolve_source_task


def main():
    assert sys.version_info[:2] == (3, 12)
    assert airflow.__version__ == '2.11.2'
    assert os.environ['MEDICALCARE_TRAINING_ENABLED'] == 'false'
    assert os.environ['MEDICALCARE_RAG_INGESTION_ENABLED'] == 'false'
    bag = DagBag(dag_folder='/opt/airflow/dags', include_examples=False)
    assert not bag.import_errors, bag.import_errors
    expected = {'ingest_data', 'medicalcare_training_pipeline',
                'medicalcare_training_orchestrator_wrapper', 'medicalcare_runtime_smoke'}
    assert set(bag.dags) == expected
    for dag in bag.dags.values():
        assert dag.schedule_interval is None
        assert dag.is_paused_upon_creation is True
        dag.validate()
        SerializedDAG.to_dict(dag)
    blocked = 0
    for call in [tasks.run_data_ingestion, tasks.run_data_validation, tasks.run_data_transformation,
                 tasks.run_model_training, tasks.run_model_evaluation, orchestrator_tasks.run_training_orchestrator,
                 lambda: index_task({}, {'source_files': []}), lambda: resolve_source_task({})]:
        try:
            call()
        except RuntimeError as exc:
            assert 'disabled' in str(exc)
            blocked += 1
        else:
            raise AssertionError('Disabled pipeline was allowed to execute')
    assert not any(name in sys.modules for name in ('torch', 'mlflow', 'medical_ai.bootstrap.container'))
    if '--execute-smoke' in sys.argv:
        # dags.test executes only this allowlisted DAG; no training DAG is tested or triggered.
        run = bag.get_dag('medicalcare_runtime_smoke').test()
        assert run.state == 'success'
    print(json.dumps({'python': '3.12', 'airflow': airflow.__version__, 'dags_parsed': len(expected),
                      'disabled_entrypoints_checked': blocked, 'training_executed': False,
                      'clinical_enabled': False, 'smoke_dag_executed': '--execute-smoke' in sys.argv}))


if __name__ == '__main__':
    main()
