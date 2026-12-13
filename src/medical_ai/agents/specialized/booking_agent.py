from typing import get_args

from medical_ai.agents.domain.chat import CLINICAL, HEALTH, ToolName
from medical_ai.agents.specialized.base import Specialist


class BookingAgent(Specialist):
    name = "booking"
    capabilities = frozenset(get_args(ToolName)) - CLINICAL - HEALTH
