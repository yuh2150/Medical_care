from __future__ import annotations

import pytest

from medical_ai.api.dependencies.auth import AuthSettings


def test_production_requires_external_and_internal_api_keys(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")

    with pytest.raises(RuntimeError, match="API_KEY, INTERNAL_API_KEY"):
        AuthSettings.from_env().validate_startup()


def test_production_rejects_dev_auth_bypass(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("API_KEY", "external")
    monkeypatch.setenv("INTERNAL_API_KEY", "internal")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")

    with pytest.raises(RuntimeError, match="DEV_AUTH_BYPASS"):
        AuthSettings.from_env().validate_startup()


def test_production_rejects_same_public_and_internal_key(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("API_KEY", "same")
    monkeypatch.setenv("INTERNAL_API_KEY", "same")
    with pytest.raises(RuntimeError, match="must be different"):
        AuthSettings.from_env().validate_startup()


def test_create_app_rejects_missing_production_auth_secrets(monkeypatch):
    from medical_ai.bootstrap.api import create_app

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("INTERNAL_API_KEY", raising=False)
    monkeypatch.delenv("DEV_AUTH_BYPASS", raising=False)

    with pytest.raises(RuntimeError, match="API_KEY, INTERNAL_API_KEY"):
        create_app()
