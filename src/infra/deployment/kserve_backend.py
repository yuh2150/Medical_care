from __future__ import annotations

import json
from pathlib import Path

from .backend import DeploymentBackend


class KServeDeploymentBackend(DeploymentBackend):
    def __init__(self, *, namespace: str = "default", service_name: str = "model"):
        self.namespace = namespace
        self.service_name = service_name

    def build_manifest(self, *, model_uri: str, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "apiVersion": "serving.kserve.io/v1beta1",
            "kind": "InferenceService",
            "metadata": {"name": self.service_name, "namespace": self.namespace},
            "spec": {
                "predictor": {
                    "model": {
                        "modelFormat": {"name": "mlflow"},
                        "storageUri": model_uri,
                    }
                }
            },
        }
        path = output_dir / "kserve_inferenceservice.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path
