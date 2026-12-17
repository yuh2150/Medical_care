from __future__ import annotations

from fastapi import FastAPI

from medical_ai.bootstrap.container import ApplicationContainer, build_container


def create_app(container: ApplicationContainer | None = None) -> FastAPI:
    """Compose the HTTP application with concrete platform adapters."""
    from medical_ai.api.app import create_api_application
    from medical_ai.api.dependencies.auth import validate_auth_settings

    validate_auth_settings()
    container = container or build_container()
    app = create_api_application(container)
    if container.settings.database_init_on_startup:
        app.add_event_handler("startup", container.initialize_database)
    if container.settings.model_preload_on_startup:
        app.add_event_handler("startup", container.preload_model)
    return app
