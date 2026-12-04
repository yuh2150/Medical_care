from __future__ import annotations

import os

import pytest

os.environ.setdefault("OTEL_TRACING_ENABLED", "false")


@pytest.fixture(autouse=True)
def reset_runtime_settings(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "ENVIRONMENT",
        "APP_ENV",
        "API_KEY",
        "INTERNAL_API_KEY",
        "JWT_SECRET",
        "JWT_ALG",
        "JWT_ISSUER",
        "JWT_AUDIENCE",
        "DEV_AUTH_BYPASS",
        "DATABASE_INIT_ON_STARTUP",
    ):
        monkeypatch.delenv(name, raising=False)

    from medical_ai.api.dependencies.auth import get_auth_settings

    get_auth_settings.cache_clear()
    yield
    get_auth_settings.cache_clear()
