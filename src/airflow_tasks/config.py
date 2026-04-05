import os
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(os.getenv("AIRFLOW_CONFIG_DIR", str(REPO_ROOT / "configs" / "airflow"))).resolve()


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge for nested airflow runtime config."""

    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_runtime_config() -> Dict[str, Any]:
    env_name = os.getenv("AIRFLOW_ENV", "dev").lower()
    base_cfg = _load_yaml(CONFIG_DIR / "base.yaml")
    env_cfg = _load_yaml(CONFIG_DIR / f"{env_name}.yaml")
    config = _merge_dicts(base_cfg, env_cfg)
    config.setdefault("env", env_name)
    # Optional direct env override for one-off local runs.
    mlflow_uri = os.getenv("AIRFLOW_MLFLOW_TRACKING_URI")
    if mlflow_uri:
        config["mlflow_tracking_uri"] = mlflow_uri
    return config
