from __future__ import annotations

from pathlib import Path
from typing import Any

from medical_ai.core.env import env_first


def get_local_artifacts_root() -> Path:
    """Local working directory for pipeline artifacts.

    Even when using MinIO/S3 as the persistent artifact store, the pipeline still
    needs a local workspace to read/write files (e.g., unzip, image transforms).
    This path is intended to be ephemeral and git-ignored.
    """

    value = env_first("ARTIFACTS_LOCAL_ROOT", "APP_ARTIFACTS_ROOT")
    if value:
        return Path(value).resolve()

    # Default: keep artifacts out of repo root.
    return Path(".cache/medicalcare/artifacts").resolve()


def rewrite_artifacts_paths(obj: Any, *, local_root: Path, old_root: str = "artifacts") -> Any:
    """Recursively rewrite strings that start with `old_root/` to `local_root/...`.

    Works for dict/list/tuple and Box/ConfigBox (treated as dict-like via `items`).
    """

    old_prefix = f"{old_root}/"
    local_root_str = local_root.as_posix().rstrip("/")

    if isinstance(obj, str):
        normalized = obj.replace("\\", "/")
        if normalized == old_root:
            return local_root_str
        if normalized.startswith(old_prefix):
            return f"{local_root_str}/{normalized[len(old_prefix):]}"
        return obj

    if isinstance(obj, list):
        return [rewrite_artifacts_paths(v, local_root=local_root, old_root=old_root) for v in obj]

    if isinstance(obj, tuple):
        return tuple(rewrite_artifacts_paths(v, local_root=local_root, old_root=old_root) for v in obj)

    if isinstance(obj, dict):
        return {k: rewrite_artifacts_paths(v, local_root=local_root, old_root=old_root) for k, v in obj.items()}

    # ConfigBox/Box: behave dict-like (has items and can be iterated)
    if hasattr(obj, "items"):
        try:
            return {k: rewrite_artifacts_paths(v, local_root=local_root, old_root=old_root) for k, v in obj.items()}
        except Exception:
            return obj

    return obj
