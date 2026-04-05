import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from .config import ObservabilitySettings
from .logging_config import bind_request_context, clear_request_context, get_logger
from .metrics import ObservabilityMetrics


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Request-scoped context for request_id + metrics."""

    def __init__(self, app, metrics: ObservabilityMetrics, settings: ObservabilitySettings):
        super().__init__(app)
        self.metrics = metrics
        self.settings = settings
        self.logger = get_logger(__name__)

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        request_id = request.headers.get(self.settings.request_id_header) or str(uuid.uuid4())
        bind_request_context(
            request_id=request_id,
            path=request.url.path,
            method=request.method,
        )

        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers.setdefault(self.settings.request_id_header, request_id)
            return response
        except Exception:  # noqa: BLE001
            status_code = 500
            self.logger.exception(
                "request failed",
                request_id=request_id,
                path=request.url.path,
                method=request.method,
            )
            raise
        finally:
            duration = time.perf_counter() - start
            if self.metrics and self.settings.metrics_enabled:
                if request.scope.get("_observability_http_recorded"):
                    clear_request_context()
                    return
                request.scope["_observability_http_recorded"] = True
                route = request.scope.get("route")
                path = getattr(route, "path", request.url.path)
                self.metrics.observe_request(
                    method=request.method,
                    path=path,
                    status_code=status_code,
                    duration=duration,
                    service=self.settings.service_name,
                )
            clear_request_context()
