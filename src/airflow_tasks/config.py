import os
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs" / "airflow"


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def _merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged


def load_runtime_config() -> Dict[str, Any]:
    env_name = os.getenv("AIRFLOW_ENV", "dev").lower()
    base_cfg = _load_yaml(CONFIG_DIR / "base.yaml")
    env_cfg = _load_yaml(CONFIG_DIR / f"{env_name}.yaml")
    config = _merge_dicts(base_cfg, env_cfg)
    config.setdefault("env", env_name)
    return config
