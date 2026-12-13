from medical_ai.agents.domain.chat import HEALTH, ToolCall
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.specialized.base import Specialist


class HealthCheckAgent(Specialist):
    name = "health_check"
    capabilities = HEALTH | {"recommend_specialty"}

    def execute(
        self, call: ToolCall, actor: Actor, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ):
        if call.tool in {"triage_patient", "collect_symptoms"}:
            flags = ToolCall(tool="check_red_flags", arguments=call.arguments)
            result = super().execute(flags, actor, token)
            if isinstance(result, dict) and result.get("urgency") == "emergency":
                return result
        return super().execute(call, actor, token, confirmed=confirmed)
