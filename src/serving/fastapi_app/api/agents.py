from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from observability.logging_config import get_logger
from agents.base import AgentContext
from agents.core.settings import AgentsSettings
from agents.factory import create_agent
from serving.fastapi_app.dependencies.auth import auth_guard
from serving.fastapi_app.schemas.agents import AgentRunRequest, AgentRunResponse

logger = get_logger(__name__)

router = APIRouter(prefix="/v1/agents", tags=["agents"], dependencies=[Depends(auth_guard)])


@router.get("/health")
def agents_health():
    settings = AgentsSettings()
    return {"status": "ok", "enabled": settings.enabled, "default_agent": settings.default_agent}


@router.post("/run", response_model=AgentRunResponse)
def run_agent(request: AgentRunRequest):
    settings = AgentsSettings()
    if not settings.enabled:
        raise HTTPException(status_code=503, detail="Agents subsystem is disabled (AGENTS_ENABLED=false)")

    try:
        agent = create_agent(request.agent_name)
        payload = agent.run(
            request.message,
            context=AgentContext(user_id=request.user_id, request_id=request.request_id),
            image_path=request.image_path,
            top_k=request.top_k,
        )
        return AgentRunResponse(result=payload)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("agent_run_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=str(exc)) from exc
