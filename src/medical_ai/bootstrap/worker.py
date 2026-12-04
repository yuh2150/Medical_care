from __future__ import annotations

from medical_ai.bootstrap.container import ApplicationContainer, build_container


def create_worker_container() -> ApplicationContainer:
    """Worker composition root kept separate from FastAPI application creation."""
    return build_container()
