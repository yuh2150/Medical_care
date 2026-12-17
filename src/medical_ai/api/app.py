from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from medical_ai.api.api.agents import router as agents_router
from medical_ai.api.api.claims import router as claims_router
from medical_ai.api.api.documents import router as documents_router
from medical_ai.api.api.inference import router as inference_router
from medical_ai.api.api.internal import router as internal_router
from medical_ai.api.api.knowledge_graph import router as graph_router
from medical_ai.api.api.rag import router as rag_router
from medical_ai.api.dependencies.auth import auth_guard, validate_auth_settings
from medical_ai.api.middleware.rate_limit import SlidingWindowRateLimitMiddleware
from medical_ai.platform.observability.config import ObservabilitySettings
from medical_ai.platform.observability.logging_config import get_logger, setup_logging
from medical_ai.platform.observability.metrics import ObservabilityMetrics
from medical_ai.platform.observability.middleware import RequestContextMiddleware
from medical_ai.platform.observability.tracing import init_tracer, instrument_fastapi_app, trace_function

if TYPE_CHECKING:
    from medical_ai.bootstrap.container import ApplicationContainer


class PredictionRequest(BaseModel):
    features: list[float]


class ImagePredictionRequest(BaseModel):
    image_path: str


def create_api_application(container: ApplicationContainer) -> FastAPI:
    """Create HTTP adapters; all concrete runtime dependencies come from bootstrap."""
    validate_auth_settings()
    settings = ObservabilitySettings()
    setup_logging(settings)
    tracer_provider = init_tracer(settings)
    metrics = ObservabilityMetrics(namespace=settings.service_name.replace("-", "_"))
    logger = get_logger(__name__)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if hasattr(container, "close"):
                container.close()

    app = FastAPI(title=settings.service_name, version="0.1.0", lifespan=lifespan)
    app.state.container = container

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Never echo raw rejected input values (may contain PHI or credentials).
        sanitized = [
            {"loc": list(err.get("loc", ())), "msg": err.get("msg", "Invalid value"), "type": err.get("type", "value_error")}
            for err in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": sanitized})

    instrument_fastapi_app(app, tracer_provider=tracer_provider, settings=settings)
    app.add_middleware(SlidingWindowRateLimitMiddleware)
    app.add_middleware(RequestContextMiddleware, metrics=metrics, settings=settings)
    app.include_router(metrics.router(path=settings.metrics_path))
    app.include_router(inference_router)
    app.include_router(internal_router)
    app.include_router(rag_router)
    app.include_router(graph_router)
    app.include_router(agents_router)
    app.include_router(claims_router)
    app.include_router(documents_router)
    _register_legacy_routes(app, container, metrics, logger, settings.service_name)
    return app


def _register_legacy_routes(app: FastAPI, container: ApplicationContainer, metrics: ObservabilityMetrics, logger, service_name: str) -> None:
    @app.get("/health")
    async def health():
        return {"status": "ok", "service": service_name}

    @app.get("/health/live")
    async def health_live():
        return {"status": "ok", "service": service_name}

    @app.get("/health/ready")
    async def health_ready():
        try:
            model = container.model_predictor.load()
        except Exception as exc:  # noqa: BLE001 - retain existing third-party failure boundary
            logger.warning("readiness model unavailable", error_type=type(exc).__name__)
            model = None
        payload = {"status": "ok" if model is not None else "not_ready", "service": service_name}
        payload.update(container.model_predictor.status())
        return JSONResponse(payload, status_code=200 if model is not None else 503)

    @app.post("/predict", dependencies=[Depends(auth_guard)])
    async def predict(request: PredictionRequest):
        raise HTTPException(status_code=410, detail="Legacy numeric demo retired. Use authenticated image upload at /v1/predict.")

    @app.post("/predict_image", dependencies=[Depends(auth_guard)])
    async def predict_image(request: ImagePredictionRequest):
        raise HTTPException(status_code=410, detail="Use /v1/predict to upload an image")

    @app.post("/train", dependencies=[Depends(auth_guard)])
    @trace_function("train_model", attributes={"component": "ml_pipeline", "stage": "training"})
    async def train():
        raise HTTPException(status_code=410, detail="Legacy training trigger retired; no training job was created.")
