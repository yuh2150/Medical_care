"""Compatibility configuration facade for generic registry/deployment and SCIN acceptance."""

from pathlib import Path
from types import SimpleNamespace

import yaml

from medical_ai.ml.config.acceptance import load_acceptance
from medical_ai.ml.config.entities import ModelDeploymentConfig, ModelRegistryConfig


class ConfigurationManager:
    def __init__(self, config_filepath=Path("configs/config.yaml"), **_):
        self.config = {}
        manifest = yaml.safe_load(Path(config_filepath).read_text())
        for name in manifest.get("includes", []):
            payload = yaml.safe_load((Path(config_filepath).parent / name).read_text()) or {}
            self.config.update(payload)

    def get_model_evaluation_config(self):
        limits, digest = load_acceptance()
        config = dict(self.config.get("model_evaluation", {}))
        config.update({k: v for k, v in limits.items() if k.startswith(("min_", "max_"))})
        config.update(latency_tolerance_ms=0.0, thresholds_sha256=digest)
        return SimpleNamespace(**config)

    def get_model_registry_config(self):
        return ModelRegistryConfig(**dict(self.config.get("model_registry", {})))

    def get_model_deployment_config(self):
        return ModelDeploymentConfig(**dict(self.config.get("model_deployment", {})))
