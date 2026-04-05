from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    message: str = Field(..., min_length=1)
    agent_name: Optional[str] = Field(default=None, description="Optional override; default comes from DEFAULT_AGENT")
    image_path: Optional[str] = Field(default=None, description="Optional image URI/path for ML inference")
    top_k: Optional[int] = Field(default=None, ge=1, le=50)

    user_id: Optional[str] = None
    request_id: Optional[str] = None


class AgentRunResponse(BaseModel):
    result: Dict[str, Any]
