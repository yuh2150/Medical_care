"""Execute authorized Core capabilities; state changes require explicit confirmation."""

import logging
import time

from medical_ai.agents.domain.chat import ToolCall
from medical_ai.agents.domain.identity import Actor
from medical_ai.agents.policies.confirmation_policy import ConfirmationPolicy
from medical_ai.agents.policies.permission_policy import PermissionPolicy
from medical_ai.agents.services.core_gateway import CoreGateway
from medical_ai.agents.tools.catalog import FIELDS, tool_schemas

logger = logging.getLogger(__name__)


class CoreToolRegistry:
    def __init__(self, core: CoreGateway, clinical_enabled: bool = False):
        self.core, self.clinical_enabled = core, clinical_enabled

    def authorize(self, call: ToolCall, actor: Actor):
        PermissionPolicy.authorize(call, actor, clinical_enabled=self.clinical_enabled, fields=FIELDS)

    def execute(
        self, call: ToolCall, actor: Actor, token: str, *, confirmed: bool = False, idempotency_key: str | None = None
    ):
        self.authorize(call, actor)
        ConfirmationPolicy.require(call, confirmed)
        started = time.monotonic()
        try:
            return self.core.run(
                call.tool,
                call.arguments.model_dump(exclude_none=True),
                token,
                confirmed=confirmed,
                idempotency_key=idempotency_key,
            )
        finally:
            # Deliberately exclude subject, credentials, arguments, text, results and exceptions.
            logger.info("care_tool name=%s elapsed_ms=%d", call.tool, (time.monotonic() - started) * 1000)

    def schemas(self, actor: Actor) -> list[dict]:
        return tool_schemas(actor, clinical_enabled=self.clinical_enabled)
