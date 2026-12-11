"""Offline actionlint + Helm checks used identically by local validation and CI."""
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ACTIONLINT = 'rhysd/actionlint:1.7.7@sha256:887a259a5a534f3c4f36cb02dca341673c6089431057242cdc931e9f133147e9'
HELM = 'alpine/helm:3.17.3@sha256:d899e6316789fec04ee95300a18e454b7942539cbb3d89bde3e0655d6ca2e895'


def run(image, args, *, success=True):
    result = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '-v', f'{ROOT}:/repo:ro',
                             '-w', '/repo', image, *args], capture_output=True, text=True, check=False)
    if (result.returncode == 0) != success:
        raise RuntimeError('Delivery validation failed: ' + result.stdout + result.stderr)
    return result.stdout


def main():
    run(ACTIONLINT, ['.github/workflows/ci.yml', '.github/workflows/cd.yml'])
    chart = 'infrastructure/helm/medicalcare-mlops'
    result = {'actionlint': 'passed', 'helm': {}, 'cluster_requests': 0, 'production_deployed': False}
    for environment in ('staging', 'prod'):
        values = f'deployments/{environment}/values.yaml'
        run(HELM, ['lint', chart, '--strict', '-f', values])
        rendered = run(HELM, ['template', 'offline-validation', chart, '-f', values])
        objects = [obj for obj in yaml.safe_load_all(rendered) if obj]
        deployment = next(obj for obj in objects if obj['kind'] == 'Deployment')
        container = deployment['spec']['template']['spec']['containers'][0]
        assert container['readinessProbe']['httpGet']['path'] == '/health/ready'
        assert container['envFrom'][0]['secretRef']['name']
        env = {item['name']: item['value'] for item in container['env']}
        assert env['DATABASE_INIT_ON_STARTUP'] == 'false'
        assert env['MODEL_RELEASE_OPERATIONS_ENABLED'] == 'false'
        run(HELM, ['template', 'negative-check', chart, '-f', values, '--set', 'secretEnv.existingSecret='], success=False)
        result['helm'][environment] = {'lint': 'passed', 'render': 'passed', 'missing_secret_rejected': True}
    output = ROOT / 'integration/remediation/evidence/delivery-results.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print('Delivery checks passed: actionlint, staging/prod Helm lint/render, missing-secret rejection. No cluster contacted.')


if __name__ == '__main__':
    main()
