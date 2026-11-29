from __future__ import annotations

from medical_ai.agents.domain.models import (
    AgentRequest,
    AgentResponse,
    CitationReference,
    ClinicalSafetyState,
    ToolResult,
)
from medical_ai.rag.application.clinical_safety import MedicalSafetyGate


class ClinicalPolicy:
    """Require evidence-backed RAG answers and clinical review for model output."""

    def evaluate(
        self,
        *,
        request: AgentRequest,
        tool_results: list[ToolResult],
        citations: list[CitationReference],
    ) -> tuple[ClinicalSafetyState, AgentResponse]:
        result = tool_results[-1] if tool_results else None
        if result is None:
            reason = "No authorized tool result is available for a clinical response."
            return self._escalation(request, citations, reason)

        rag_result = next((item for item in reversed(tool_results) if item.tool_name == "rag"), None)
        evidence_result = next(
            (item for item in reversed(tool_results) if item.tool_name == "evidence_validation"), None
        )
        vision_result = next((item for item in reversed(tool_results) if item.tool_name == "ml_inference"), None)
        document_result = next((item for item in reversed(tool_results) if item.tool_name == "document_metadata"), None)
        document_analysis = next(
            (item for item in reversed(tool_results) if item.tool_name == "document_analysis"), None
        )
        claim_result = next((item for item in reversed(tool_results) if item.tool_name == "claim_verification"), None)
        patient_result = next(
            (item for item in reversed(tool_results) if item.tool_name == "get_patient_summary"), None
        )
        proposal_result = next(
            (item for item in reversed(tool_results) if item.tool_name == "create_booking_proposal"), None
        )
        proposal_status = next(
            (item for item in reversed(tool_results) if item.tool_name == "get_booking_proposal_status"), None
        )
        protected_tools = {
            "get_patient_profile", "get_patient_history", "get_patient_social_context", "get_patient_summary",
            "search_specialties", "find_doctors", "get_available_slots", "create_booking_proposal",
            "get_booking_proposal_status",
        }
        if any(item.tool_name in protected_tools and item.status != "success" for item in tool_results):
            return self._escalation(request, [], "Patient or booking authorization/data validation did not pass.")

        if rag_result is not None:
            if (rag_result.status != "success" or rag_result.data.get("insufficient_evidence") or not citations
                    or rag_result.data.get("citation_evidence_valid") is not True
                    or MedicalSafetyGate().answer_risk(str(rag_result.data.get("answer", ""))) is not None):
                return self._escalation(request, [], "Retrieved evidence is insufficient for a clinical response.")
            if evidence_result is not None and (
                evidence_result.status != "success"
                or evidence_result.data.get("validation_status") != "valid"
            ):
                return self._escalation(request, [], "Evidence validation did not pass.")
            if claim_result is not None:
                decisions = claim_result.data.get("decisions", [])
                unsafe = [item for item in decisions if item.get("verdict") not in {"SUPPORTED", "OUT_OF_SCOPE"}]
                if unsafe or claim_result.data.get("requires_review"):
                    reason = "Semantic claim verification requires clinician review."
                    safety, response = self._escalation(request, citations, reason)
                    return safety, response.model_copy(update={"requires_clinician_review": True})
            answer = str(rag_result.data["answer"])
            answer = self._append_patient_and_booking(answer, patient_result, proposal_result or proposal_status)
            tools = [item.tool_name for item in tool_results if item.status == "success"]
            if vision_result is not None:
                if vision_result.status != "success":
                    return self._escalation(request, citations, "Vision inference is unavailable.")
                vision_data = vision_result.data.get("prediction") or vision_result.data
                prediction = vision_data.get("predicted_class", "unknown")
                score = vision_data.get("raw_model_score", vision_data.get("confidence", 0.0))
                reason = "Image model output requires clinician review and is not a diagnosis."
                answer = f"{answer}\n\nImage model abstained: {prediction} (raw model score {score}). {reason}"
                return ClinicalSafetyState(escalated=True, reason=reason), AgentResponse(
                    answer=answer, citations=citations, escalated=True, escalation_reason=reason,
                    request_id=request.request_id, tools_used=tools, requires_clinician_review=True,
                )
            return ClinicalSafetyState(), AgentResponse(
                answer=answer, citations=citations, escalated=False, request_id=request.request_id,
                tools_used=tools,
            )

        if patient_result is not None:
            answer = self._append_patient_and_booking(
                str(patient_result.data.get("summary", "No structured clinical facts are available.")),
                None, proposal_result or proposal_status,
            )
            source = patient_result.data.get("source", {})
            answer += (
                f"\n\nSource: {source.get('source', 'unknown')} "
                f"(revision {source.get('source_revision', 'unknown')}; synthetic/unverified)."
            )
            answer += f"\n\nLimitations: {patient_result.data.get('limitations', 'Clinical review required.')}"
            answer += f" Review status: {patient_result.data.get('clinical_review_status', 'required')}"
            return ClinicalSafetyState(), AgentResponse(
                answer=answer, citations=[], escalated=False, request_id=request.request_id,
                tools_used=[item.tool_name for item in tool_results if item.status == "success"],
            )

        booking_result = proposal_result or proposal_status
        if booking_result is not None:
            proposal = booking_result.data.get("proposal", {})
            answer = (
                f"Booking proposal {proposal.get('proposal_id')} for {proposal.get('appointment_date')} "
                f"at {proposal.get('start_time')} is {proposal.get('status')}. "
                "This is not an appointment. Explicit confirmation in Medical Core is required."
            )
            return ClinicalSafetyState(), AgentResponse(
                answer=answer, citations=[], escalated=False, request_id=request.request_id,
                tools_used=[item.tool_name for item in tool_results if item.status == "success"],
            )

        if claim_result is not None:
            decisions = claim_result.data.get("decisions", [])
            verdicts = ", ".join(str(item.get("verdict")) for item in decisions) or "INSUFFICIENT_EVIDENCE"
            review = bool(claim_result.data.get("requires_review"))
            reason = "Claim verification requires clinician review." if review else None
            return ClinicalSafetyState(escalated=review, reason=reason), AgentResponse(
                answer=f"Claim verification result: {verdicts}.",
                citations=claim_result.citations,
                escalated=review,
                escalation_reason=reason,
                request_id=request.request_id,
                tools_used=[claim_result.tool_name],
                requires_clinician_review=review,
            )

        if document_analysis is not None:
            if document_analysis.status != "success":
                return self._escalation(request, [], "Document analysis is unavailable or insufficient.")
            review = bool(document_analysis.data.get("requires_review"))
            reason = "Document analysis requires clinician review." if review else None
            if document_analysis.data.get("mode") == "question":
                answer = str(document_analysis.data.get("answer", "Insufficient evidence."))
            else:
                bullets = document_analysis.data.get("summary_bullets", [])
                answer = "Document extractive summary:\n- " + "\n- ".join(bullets) if bullets else (
                    "No safe extractive summary is available."
                )
            return ClinicalSafetyState(escalated=review, reason=reason), AgentResponse(
                answer=answer,
                citations=document_analysis.citations,
                escalated=review,
                escalation_reason=reason,
                request_id=request.request_id,
                tools_used=[document_analysis.tool_name],
                requires_clinician_review=review,
            )

        if vision_result is not None:
            if vision_result.status != "success":
                return self._escalation(request, [], "Vision inference is unavailable.")
            vision_data = vision_result.data.get("prediction") or vision_result.data
            prediction = vision_data.get("predicted_class", "unknown")
            score = vision_data.get("raw_model_score", vision_data.get("confidence", 0.0))
            reason = "Image model output requires clinician review and is not a diagnosis."
            return ClinicalSafetyState(escalated=True, reason=reason), AgentResponse(
                answer=f"Image model abstained: {prediction} (raw model score {score}). {reason}",
                citations=[],
                escalated=True,
                escalation_reason=reason,
                request_id=request.request_id,
                tools_used=[vision_result.tool_name],
                requires_clinician_review=True,
            )

        if document_result is not None:
            if document_result.status != "success":
                return self._escalation(request, [], "Document metadata is unavailable or not authorized.")
            return ClinicalSafetyState(), AgentResponse(
                answer=(
                    f"Document metadata is available for {document_result.data['source_name']}. "
                    "This capability does not provide structured clinical analysis or summarization."
                ),
                citations=[], escalated=False, request_id=request.request_id,
                tools_used=[document_result.tool_name],
            )

        return self._escalation(request, citations, "No supported specialist produced a verified response.")

    @staticmethod
    def _append_patient_and_booking(
        answer: str, patient_result: ToolResult | None, proposal_result: ToolResult | None,
    ) -> str:
        if patient_result is not None:
            answer += "\n\nAuthorized patient context (not sent to the knowledge provider):\n"
            answer += str(patient_result.data.get("summary", "No structured facts available."))
            answer += "\nThis context is synthetic/unverified and is not a diagnosis."
            source = patient_result.data.get("source", {})
            answer += (
                f" Source: {source.get('source', 'unknown')} "
                f"(revision {source.get('source_revision', 'unknown')})."
            )
        if proposal_result is not None:
            proposal = proposal_result.data.get("proposal", {})
            answer += (
                f"\n\nBooking proposal {proposal.get('proposal_id')} for "
                f"{proposal.get('appointment_date')} at {proposal.get('start_time')}. "
                "No booking was created; explicit confirmation in Medical Core is required."
            )
        return answer

    @staticmethod
    def _escalation(
        request: AgentRequest, citations: list[CitationReference], reason: str
    ) -> tuple[ClinicalSafetyState, AgentResponse]:
        safety = ClinicalSafetyState(escalated=True, reason=reason)
        return safety, AgentResponse(
            answer="I cannot provide a clinical conclusion from the available evidence. Please escalate to a qualified clinician.",
            citations=citations,
            escalated=True,
            escalation_reason=reason,
            request_id=request.request_id,
            tools_used=[item.tool_name for item in []],
        )
