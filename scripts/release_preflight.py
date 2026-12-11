"""Validate release inputs without contacting a cluster or revealing kubeconfig content."""
import base64
import binascii
import os
from urllib.parse import urlparse

import yaml


def validate_inputs(environment, smoke_url, encoded_config):
    if environment not in {'staging', 'production'}:
        raise ValueError('Unknown deployment environment')
    parsed = urlparse(smoke_url)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment):
        raise ValueError('A configured HTTPS readiness origin is required')
    try:
        config = yaml.safe_load(base64.b64decode(encoded_config, validate=True))
    except (ValueError, binascii.Error, yaml.YAMLError, UnicodeError):
        raise ValueError('Invalid environment-specific kubeconfig') from None
    if not isinstance(config, dict) or not all(config.get(key) for key in ('clusters', 'contexts', 'users', 'current-context')):
        raise ValueError('Incomplete environment-specific kubeconfig')


if __name__ == '__main__':
    validate_inputs(os.getenv('DEPLOYMENT_ENVIRONMENT'), os.getenv('SMOKE_TEST_URL', ''), os.getenv('KUBE_CONFIG_B64', ''))
    print('Release input preflight passed; no cluster request was sent.')
