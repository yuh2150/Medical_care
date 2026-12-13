"""Conservative local emergency gate, shared by the conversation workflow."""

from medical_ai.agents.domain.chat import ChatRequest
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate


class EmergencyPolicy:
    @staticmethod
    def detect(payload: ChatRequest) -> bool:
        # Reuse the existing runtime's conservative guard; never infer a negative assessment.
        text = payload.message
        if payload.action:
            args = payload.action.arguments
            text += "\n" + (args.query or "") + "\n" + (args.reason or "")
            if args.symptoms:
                text += "\n" + args.symptoms.description
                if any(
                    getattr(args.symptoms, field) is True
                    for field in (
                        "severeBreathingDifficulty",
                        "chestPain",
                        "strokeSigns",
                        "unconscious",
                        "severeBleeding",
                    )
                ):
                    return True
        return MedicalSafetyGate().question_risk(text) == "emergency"
