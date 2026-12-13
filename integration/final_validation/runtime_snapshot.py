"""Read-only operational/data/model snapshot; emit aggregates, never secret or medical bodies."""
import argparse
import json
import sqlite3
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-integration', action='store_true', help='Include ephemeral Neo4j/OpenSearch drill services')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / 'src'))
    from medical_ai.ml.reliability.dataset_audit import audit_manifests, file_sha256
    from medical_ai.ml.reliability.evaluation import evaluate_classification

    result = {'tested_at': datetime.now(UTC).isoformat(), 'health': {}, 'production_accepted': False}
    endpoints = {
        'core_via_next': 'http://127.0.0.1:3330/api/v1/health/ready',
        'rag_ingestion': 'http://127.0.0.1:18800/health/ready',
        'synthetic_companion': 'http://127.0.0.1:18802/health/ready',
        'minio': 'http://127.0.0.1:59000/minio/health/ready',
        'qdrant': 'http://127.0.0.1:56335/readyz',
        'prometheus': 'http://127.0.0.1:19090/-/ready',
        'grafana': 'http://127.0.0.1:13301/api/health',
        'loki': 'http://127.0.0.1:13100/ready',
        'tempo': 'http://127.0.0.1:13200/ready',
        'airflow': 'http://127.0.0.1:18080/health',
    }
    if args.include_integration:
        endpoints.update(neo4j_integration='http://127.0.0.1:57474', opensearch_integration='http://127.0.0.1:58001/_cluster/health')
    with httpx.Client(timeout=10, trust_env=False) as client:
        for name, url in endpoints.items():
            try:
                response = client.get(url)
                result['health'][name] = {'http_status': response.status_code, 'status': 'PASS' if response.status_code == 200 else 'FAIL'}
                if name == 'airflow' and response.status_code == 200:
                    result['health'][name]['components'] = {k: v.get('status') for k, v in response.json().items() if isinstance(v, dict)}
                    if any(v != 'healthy' for k, v in result['health'][name]['components'].items() if k in {'scheduler', 'metadatabase'}):
                        result['health'][name]['status'] = 'FAIL'
            except httpx.HTTPError:
                result['health'][name] = {'status': 'FAIL', 'reason': 'connection_or_timeout'}
        targets = client.get('http://127.0.0.1:19090/api/v1/targets').json()['data']['activeTargets']
        result['monitoring_targets'] = [{'job': t['labels'].get('job'), 'health': t['health']} for t in targets]
        rules = client.get('http://127.0.0.1:19090/api/v1/rules').json()['data']['groups']
        result['monitoring_rules'] = [{'name': g['name'], 'rule_count': len(g['rules'])} for g in rules]

        def sample(_):
            start = perf_counter()
            response = client.get(endpoints['core_via_next'])
            return response.status_code, (perf_counter()-start)*1000

        with ThreadPoolExecutor(max_workers=4) as pool:
            samples = list(pool.map(sample, range(40)))
        timings = sorted(t for _, t in samples)
        result['performance'] = {'scope': 'readiness through Next/Core, concurrency=4', 'requests': len(samples),
            'http_errors': sum(s != 200 for s, _ in samples), 'p50_ms': round(statistics.median(timings),2),
            'p95_ms': round(timings[int(.95*len(timings))-1],2), 'status': 'MEASURED', 'slo_defined': False}

    result['containers'] = subprocess.run(['docker','ps','--format','{{.Names}}|{{.Status}}'],capture_output=True,text=True,check=True).stdout.splitlines()
    result['datasets'] = {}
    for name, relative in [('legacy', 'artifacts/data_transformation'), ('skin_v2', 'artifacts/skin_v2/dataset')]:
        audit = audit_manifests(ROOT / relative)
        result['datasets'][name] = {'leakage_check_passed': audit['leakage_check_passed'],
            'files_complete_at_declared_paths': audit['files_complete'],
            'overlap_counts': {k: v['count'] for k,v in audit['group_overlap'].items()},
            'splits': {k: {'rows': v['rows'], 'missing_images': v['missing_images']} for k,v in audit['splits'].items()}}
    evaluation = ROOT / 'artifacts/skin_v2/evaluation_standard20'
    predictions = np.load(evaluation / 'test_logits.npz', allow_pickle=False)
    calibration = json.loads((evaluation / 'calibration-v1.json').read_text())
    metrics = evaluate_classification(predictions['logits'], predictions['labels'], temperature=calibration['temperature'])
    gate = json.loads((evaluation / 'quality_gate.json').read_text())
    checkpoint = ROOT / 'artifacts/skin_v2/training_standard20/model_best.pt'
    if not checkpoint.is_file():
        checkpoint = ROOT / 'artifacts/skin_v2/training/model_best.pt'
    result['model'] = {'qualification_status': 'BLOCKED' if not gate['passed'] else 'REQUIRES_REVIEW',
        'quality_gate_passed': gate['passed'], 'ood_validated': gate['ood_validated'],
        'fresh_recomputed_macro_f1': metrics['macro_f1'], 'fresh_recomputed_macro_auc': metrics['macro_auroc_ovr'],
        'checkpoint_hash_matches_evaluation': file_sha256(checkpoint) == gate['model_sha256'],
        'failed_checks': [c['name'] for c in gate['checks'] if not c['passed']],
        'new_training_executed': False}
    manifest = json.loads((ROOT / 'artifacts/knowledge/v2/manifest.json').read_text(encoding='utf-8'))['records']
    result['medical_corpus'] = {'records': len(manifest), 'rights_verified': sum(bool(m.get('rights_verified')) for m in manifest),
        'clinical_approval_inferred': False}
    with sqlite3.connect((ROOT / 'mlflow.db').as_uri() + '?mode=ro', uri=True) as connection:
        result['mlflow'] = {table: connection.execute('SELECT count(*) FROM ' + table).fetchone()[0]
            for table in ['experiments', 'runs', 'registered_models', 'model_versions', 'registered_model_aliases']}
    output = ROOT / '.cache/final-integration/runtime-snapshot.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2),encoding='utf-8')
    print(json.dumps({'health': result['health'], 'performance': result['performance'], 'datasets': result['datasets'], 'model': result['model'], 'mlflow': result['mlflow']}))


if __name__ == '__main__':
    run()
