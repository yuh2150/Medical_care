from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

from fastapi import Depends, FastAPI, HTTPException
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

    app = FastAPI(title=settings.service_name, version="0.1.0")
    app.state.container = container
    instrument_fastapi_app(app, tracer_provider=tracer_provider, settings=settings)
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
        except Exception as exc:  # noqa: BLE001 - readiness must report unavailable for any model adapter failure
            logger.warning("readiness model unavailable", error_type=type(exc).__name__)
            model = None
        payload = {"status": "ok" if model is not None else "not_ready", "service": service_name}
        payload.update(container.model_predictor.status())
        return JSONResponse(payload, status_code=200 if model is not None else 503)

    @app.post("/predict", dependencies=[Depends(auth_guard)])
    async def predict(request: PredictionRequest):
        start = time.perf_counter()
        score = sum(request.features) / max(len(request.features), 1)
        duration = time.perf_counter() - start
        metrics.record_inference(model_name="dummy-model", model_alias="dummy", duration=duration, service=service_name, success=True)
        result = {"score": score, "duration_ms": duration * 1000}
        logger.info("prediction completed", feature_count=len(request.features))
        return result

    @app.post("/predict_image", dependencies=[Depends(auth_guard)])
    async def predict_image(request: ImagePredictionRequest):
        raise HTTPException(status_code=410, detail="Use /v1/predict to upload an image")

    @app.post("/train", dependencies=[Depends(auth_guard)])
    @trace_function("train_model", attributes={"component": "ml_pipeline", "stage": "training"})
    async def train():
        await asyncio.sleep(0.05)
        response = {"status": "ok"}
        logger.info("train kicked off", result=response)
        return response
