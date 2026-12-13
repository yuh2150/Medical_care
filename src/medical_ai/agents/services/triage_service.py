"""Run Core intake rules before routing; this service does not duplicate medical rules."""

from medical_ai.agents.domain.chat import ChatRequest
from medical_ai.agents.services.core_gateway import CoreGateway


class TriageService:
    def __init__(self, core: CoreGateway):
        self.core = core

    def emergency(self, payload: ChatRequest, token: str) -> bool:
        symptoms = {"description": payload.message}
        if payload.action:
            arguments = payload.action.arguments
            if arguments.symptoms:
                symptoms = arguments.symptoms.model_dump(exclude_none=True)
                symptoms["description"] += "\n" + payload.message
            symptoms["description"] += "\n" + (arguments.query or "") + "\n" + (arguments.reason or "")
        text = symptoms["description"]
        # Core intake accepts 2000 characters; overlap preserves concern phrases at chunk boundaries.
        for offset in range(0, max(1, len(text)), 1800):
            assessment = self.core.run(
                "check_red_flags",
                {
                    "symptoms": {**symptoms, "description": text[offset : offset + 2000]},
                },
                token,
            )
            if isinstance(assessment, dict) and assessment.get("urgency") == "emergency":
                return True
        return False
