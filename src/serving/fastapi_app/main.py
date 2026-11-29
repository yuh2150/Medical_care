"""Deprecated compatibility shim for the historical Uvicorn import path."""

from medical_ai.api.main import app, create_app

__all__ = ["app", "create_app"]
