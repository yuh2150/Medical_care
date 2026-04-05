import time

from fastapi import FastAPI
from pydantic import BaseModel

from observability.config import ObservabilitySettings
from observability.logging_config import get_logger, setup_logging
from observability.metrics import ObservabilityMetrics
from observability.middleware import RequestContextMiddleware
from observability.tracing import init_tracer, instrument_fastapi_app, trace_function
from serving.fastapi_app.api.agents import router as agents_router
from serving.fastapi_app.api.inference import router as inference_router
from serving.fastapi_app.api.internal import router as internal_router
from serving.fastapi_app.api.rag import router as rag_router
from serving.fastapi_app.service.inference import get_model_status, run_image_inference, _load_mlflow_model

settings = ObservabilitySettings()
setup_logging(settings)
tracer_provider = init_tracer(settings)

metrics = ObservabilityMetrics(namespace=settings.service_name.replace("-", "_"))

app = FastAPI(title=settings.service_name, version="0.1.0")

instrument_fastapi_app(app, tracer_provider=tracer_provider, settings=settings)
app.add_middleware(RequestContextMiddleware, metrics=metrics, settings=settings)
app.include_router(metrics.router(path=settings.metrics_path))
app.include_router(inference_router)
app.include_router(internal_router)
app.include_router(rag_router)
app.include_router(agents_router)

logger = get_logger(__name__)


class PredictionRequest(BaseModel):
    features: list[float]


class ImagePredictionRequest(BaseModel):
    image_path: str


@trace_function("train_model", attributes={"component": "ml_pipeline", "stage": "training"})
def train_model() -> dict:
    """Example training function to show manual tracing."""
    time.sleep(0.05)
    return {"status": "ok"}


@trace_function("run_inference", attributes={"component": "ml_pipeline", "stage": "prediction"})
def run_inference(features: list[float]) -> dict:
    start = time.perf_counter()
    score = sum(features) / max(len(features), 1)
    duration = time.perf_counter() - start
    metrics.record_inference(
        model_name="dummy-model",
        model_alias="dummy",
        duration=duration,
        service=settings.service_name,
        success=True,
    )
    return {"score": score, "duration_ms": duration * 1000}


@app.get("/health")
async def health():
    return {"status": "ok", "service": settings.service_name}


@app.get("/health/live")
async def health_live():
    return {"status": "ok", "service": settings.service_name}


@app.get("/health/ready")
async def health_ready():
    model = _load_mlflow_model()
    ready = model is not None
    payload = {"status": "ok" if ready else "not_ready", "service": settings.service_name}
    payload.update(get_model_status())
    return payload


@app.post("/predict")
async def predict(request: PredictionRequest):
    result = run_inference(request.features)
    logger.info("prediction completed", request=request.dict(), result=result)
    return result


@app.post("/predict_image")
async def predict_image(request: ImagePredictionRequest):
    result = run_image_inference(request.image_path)
    logger.info("image prediction completed", request=request.dict(), result=result)
    return result


@app.post("/train")
async def train():
    response = train_model()
    logger.info("train kicked off", result=response)
    return response
