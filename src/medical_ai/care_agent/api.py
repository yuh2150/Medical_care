"""Independent service: uvicorn medical_ai.care_agent.api:create_app --factory."""

from __future__ import annotations

import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from medical_ai.agents.domain.chat import AgentResponse, ChatRequest, ConfirmRequest
from medical_ai.agents.graph.workflow import ConversationWorkflow
from medical_ai.agents.infrastructure.openai_planner import OpenAiToolPlanner
from medical_ai.agents.memory.conversation_store import ConversationStore
from medical_ai.care_agent.backend import CoreClient, CoreError


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: str = Field(pattern=r"^(approved|rejected)$")
    note: str = Field(max_length=1000)


def create_app(supervisor: ConversationWorkflow | None = None) -> FastAPI:
    owned = supervisor is None
    if supervisor is None:
        env = os.getenv("ENVIRONMENT", "local").casefold()
        production = env in {"production", "prod", "staging"}
        origin, key = os.environ["CARE_CORE_ORIGIN"], os.environ["CARE_STATE_KEY"]
        llm_url, llm_model = os.getenv("CARE_LLM_BASE_URL"), os.getenv("CARE_LLM_MODEL")
        if bool(llm_url) != bool(llm_model):
            raise ValueError("Configure both CARE_LLM_BASE_URL and CARE_LLM_MODEL")
        if production and origin.startswith("http:"):
            raise ValueError("Production Core transport requires HTTPS")
        if production and llm_url and not llm_url.startswith("https:"):
            raise ValueError("Production LLM transport requires HTTPS")
        supervisor = ConversationWorkflow(
            CoreClient(origin, allow_local_http=not production, ca_file=os.getenv("CARE_CORE_CA_FILE")),
            ConversationStore(
                os.getenv("CARE_STATE_PATH", ".cache/care-agent/state.sqlite3"),
                key,
                int(os.getenv("CARE_RETENTION_SECONDS", "900")),
            ),
            clinical_enabled=os.getenv("CARE_CLINICAL_ENABLED", "false").casefold() == "true",
            planner=(OpenAiToolPlanner(
                base_url=llm_url,
                model=llm_model,
                api_key=os.getenv("CARE_LLM_API_KEY", ""),
                ca_file=os.getenv("CARE_LLM_CA_FILE"),
                provider=os.getenv("CARE_LLM_PROVIDER", "openai"),
                reasoning_effort=os.getenv("CARE_LLM_REASONING_EFFORT"),
            ) if llm_url and llm_model else None),
        )

    @asynccontextmanager
    async def lifespan(app):
        # Purging occurs on every request; no token or patient material is logged.
        yield
        if owned:
            supervisor.core.close()
            supervisor.store.close()
            if supervisor.planner is not None:
                supervisor.planner.close()

    app = FastAPI(title="MedicalCare Agent Orchestration", version="1.0.0", lifespan=lifespan)
    app.state.supervisor = supervisor
    bearer = HTTPBearer(auto_error=False)
    bearer_dependency = Depends(bearer)
    requests = defaultdict(deque)
    rate_lock = Lock()

    @app.exception_handler(CoreError)
    async def core_error(request: Request, exc: CoreError):
        logging.getLogger(__name__).warning("care_request_failed code=%s", exc.code)
        return JSONResponse(status_code=exc.status, content={"detail": exc.code})

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # FastAPI's default includes rejected input, potentially containing PHI/secrets.
        return JSONResponse(status_code=422, content={"detail": "invalid_agent_request"})

    @app.middleware("http")
    async def privacy_headers(request: Request, call_next):
        supervisor.store.purge()
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def identity(credentials: HTTPAuthorizationCredentials | None = bearer_dependency):
        if credentials is None or len(credentials.credentials) > 8192:
            raise HTTPException(401, "Core bearer token required")
        actor = supervisor.core.authenticate(credentials.credentials)
        now = time.monotonic()
        with rate_lock:
            key = ConversationStore.owner(actor.subject)
            # Hard bound; do not retain raw identities in the limiter.
            for old in list(requests):
                if not requests[old] or requests[old][-1] <= now - 60:
                    del requests[old]
            if key not in requests and len(requests) >= 10000:
                raise HTTPException(429, "Agent capacity reached")
            bucket = requests[key]
            while bucket and bucket[0] <= now - 60:
                bucket.popleft()
            if len(bucket) >= 30:
                raise HTTPException(429, "Agent rate limit reached")
            bucket.append(now)
        return actor, credentials.credentials

    prefix = "/api/v1/agent"
    identity_dependency = Depends(identity)

    @app.get(prefix + "/health")
    def health():
        return {
            "status": "ok",
            "clinical_enabled": supervisor.registry.clinical_enabled,
            "medical_rules_reviewed": False,
            "streaming": False,
            "conversational_tools_enabled": supervisor.planner is not None,
        }

    @app.post(prefix + "/chat", response_model=AgentResponse)
    def chat(payload: ChatRequest, auth=identity_dependency):
        return supervisor.chat(payload, *auth)

    @app.post(prefix + "/confirm", response_model=AgentResponse)
    def confirm(payload: ConfirmRequest, auth=identity_dependency):
        return supervisor.confirm(payload.confirmation_id, *auth)

    @app.get(prefix + "/conversations/{conversation_id}")
    def conversation(conversation_id: str, auth=identity_dependency):
        return supervisor.store.read(auth[0].subject, conversation_id, "conversation")[0]

    @app.delete(prefix + "/conversations/{conversation_id}", status_code=204)
    def delete(conversation_id: str, auth=identity_dependency):
        supervisor.store.delete(auth[0].subject, conversation_id)

    @app.get(prefix + "/reviews")
    def reviews(auth=identity_dependency):
        if auth[0].role not in {"doctor", "admin"}:
            raise CoreError("clinical_role_required", 403)
        return supervisor.core.request("GET", "/assistant/reviews", auth[1])

    @app.post(prefix + "/reviews/{review_id}/decision")
    def decide(review_id: str, payload: Decision, auth=identity_dependency):
        if auth[0].role not in {"doctor", "admin"}:
            raise CoreError("clinical_role_required", 403)
        return supervisor.core.request(
            "POST", f"/assistant/reviews/{review_id}/decision", auth[1], payload.model_dump()
        )

    # Application logging includes only tool name and duration. HTTP access logs should be disabled in deployment.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    return app
