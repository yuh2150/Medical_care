from __future__ import annotations

from fastapi import Request


def get_container(request: Request):
    """Expose bootstrap-wired dependencies without importing concrete adapters."""
    return request.app.state.container
