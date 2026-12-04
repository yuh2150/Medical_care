from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CHART = ROOT / "infrastructure" / "helm" / "medicalcare-mlops"


@pytest.mark.integration
def test_staging_chart_renders_secret_and_ingress_body_limit():
    helm = shutil.which("helm")
    if helm is None:
        pytest.skip("Helm CLI is not installed")
    rendered = subprocess.run(
        [helm, "template", "medicalcare-staging", str(CHART), "-f", str(ROOT / "deployments/staging/values.yaml"),
         "--set", "ingress.enabled=true", "--set", "ingress.host=staging.example.test"],
        capture_output=True, text=True, check=True,
    )
    resources = {item["kind"]: item for item in yaml.safe_load_all(rendered.stdout) if item}
    assert {"Deployment", "Service", "Ingress"}.issubset(resources)
    assert resources["Ingress"]["metadata"]["annotations"]["nginx.ingress.kubernetes.io/proxy-body-size"] == "21m"
    container = resources["Deployment"]["spec"]["template"]["spec"]["containers"][0]
    assert container["envFrom"][0]["secretRef"]["name"] == "medicalcare-staging-runtime"
    assert {item["name"]: item["value"] for item in container["env"]}["DATABASE_INIT_ON_STARTUP"] == "false"


@pytest.mark.integration
def test_chart_rejects_body_limit_below_document_cap():
    helm = shutil.which("helm")
    if helm is None:
        pytest.skip("Helm CLI is not installed")
    rendered = subprocess.run(
        [helm, "template", "medicalcare-staging", str(CHART), "-f", str(ROOT / "deployments/staging/values.yaml"),
         "--set", "ingress.enabled=true", "--set", "ingress.host=staging.example.test",
         "--set", "ingress.bodySize=10m"],
        capture_output=True, text=True, check=False,
    )
    assert rendered.returncode != 0
    assert "at least 21m" in rendered.stderr
