"""AI assertion governance only. No Cypher endpoint or graph mutation tool."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from medical_ai.api.dependencies.auth import Principal, auth_guard

router = APIRouter(prefix="/v1/knowledge-graph", tags=["knowledge-graph"])


class TransitionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["submit", "approve", "reject", "revoke"]
    expected_revision: int = Field(ge=0)


@router.post("/assertions/{assertion_id}/review")
def transition(
    assertion_id: str,
    payload: TransitionRequest,
    request: Request,
    principal: Annotated[Principal, Depends(auth_guard)],
):
    service = getattr(request.app.state.container, "graph_governance", None)
    if service is None:
        raise HTTPException(503, "Graph assertion storage is not configured")
    if len(assertion_id) > 128:
        raise HTTPException(422, "Invalid assertion ID")
    try:
        result = service.transition(
            principal=principal,
            assertion_id=assertion_id,
            expected_revision=payload.expected_revision,
            action=payload.action,
        )
    except PermissionError as exc:
        raise HTTPException(403, "Assertion review authorization or source approval denied") from exc
    except ValueError as exc:
        raise HTTPException(409, "Assertion revision or state conflict") from exc
    return {
        "assertion_id": result.assertion_id,
        "review_status": result.review_status,
        "review_revision": result.review_revision,
    }
