from __future__ import annotations

import os


def env_first(*names: str, default: str | None = None) -> str | None:
    """Return the first non-empty environment variable value in order."""

    for name in names:
        value = os.getenv(name)
        if value is not None and value != "":
            return value
    return default


def bool_env_first(*names: str, default: bool = False) -> bool:
    """Resolve a boolean flag from aliases using common truthy values."""

    value = env_first(*names)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "t", "yes", "y", "on"}
