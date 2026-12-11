import base64
from pathlib import Path

import pytest
import yaml

from scripts.release_preflight import validate_inputs

ROOT = Path(__file__).resolve().parents[2]
CONFIG = base64.b64encode(yaml.safe_dump({'clusters': [{'name': 'synthetic'}], 'contexts': [{'name': 'synthetic'}],
    'users': [{'name': 'synthetic'}], 'current-context': 'synthetic'}).encode()).decode()


def test_preflight_accepts_explicit_environment_configuration_without_network():
    validate_inputs('staging', 'https://staging.example.invalid', CONFIG)


@pytest.mark.parametrize('url', ['', 'http://staging.example.invalid', 'https://user:password@example.invalid',
    'https://example.invalid?token=secret', 'https://example.invalid#fragment'])
def test_preflight_rejects_missing_or_unsafe_readiness_url(url):
    with pytest.raises(ValueError, match='HTTPS'):
        validate_inputs('staging', url, CONFIG)


@pytest.mark.parametrize('config', ['', 'not-base64', base64.b64encode(b'{}').decode()])
def test_preflight_rejects_missing_or_incomplete_kubeconfig_without_leaking_it(config):
    with pytest.raises(ValueError, match='kubeconfig'):
        validate_inputs('production', 'https://example.invalid', config)


@pytest.mark.parametrize('job,environment,opt_in,secret', [
    ('build-and-deploy-staging', 'staging', 'ENABLE_STAGING_DEPLOY', 'STAGING_KUBE_CONFIG'),
    ('deploy-production', 'production', 'ENABLE_PRODUCTION_DEPLOY', 'PRODUCTION_KUBE_CONFIG'),
])
def test_deployment_cannot_bypass_ci_opt_in_or_environment_preflight(job, environment, opt_in, secret):
    workflow = yaml.load((ROOT / '.github/workflows/cd.yml').read_text(), Loader=yaml.BaseLoader)
    config = workflow['jobs'][job]
    assert config['needs'] == 'validation'
    assert 'always()' not in config['if']
    assert opt_in in config['if'] and "== 'true'" in config['if']
    assert config['environment'] == environment
    steps = config['steps']
    preflight = next(i for i, step in enumerate(steps) if step.get('run') == 'python scripts/release_preflight.py')
    publish = next(i for i, step in enumerate(steps) if step.get('uses', '').startswith('docker/build-push-action'))
    assert preflight < publish
    assert secret in steps[preflight]['env']['KUBE_CONFIG_B64']
    deploy = next(step['run'] for step in steps if 'helm upgrade --install' in step.get('run', ''))
    assert '--atomic --wait' in deploy
    smoke = next(step for step in steps if step.get('name') == 'Smoke test')
    assert 'if' not in smoke and '/health/ready' in smoke['run']
