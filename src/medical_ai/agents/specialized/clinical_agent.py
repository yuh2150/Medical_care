from medical_ai.agents.domain.chat import CLINICAL
from medical_ai.agents.specialized.base import Specialist


class ClinicalAssistantAgent(Specialist):
    name = "clinical_assistant"
    capabilities = CLINICAL
