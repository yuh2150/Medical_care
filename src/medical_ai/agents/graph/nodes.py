from __future__ import annotations

import time
import unicodedata

from medical_ai.agents.domain.models import EvidenceReference, PlanStep, SpecialistContext, ToolResult
from medical_ai.agents.graph.state import AgentState
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.policies.clinical_policy_engine import ClinicalPolicyEngine
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.rag.application.adaptive_graph import RELATIONAL


def classify_intent(state: AgentState) -> dict:
    message = unicodedata.normalize("NFC", state.request.message).casefold()
    intents: list[str] = []
    if any(term in message for term in ("knowledge graph", "graph lookup", "đồ thị tri thức")):
        intents.append("knowledge_graph")
    if state.request.claim_text or any(
        term in message for term in ("verify claim:", "is this claim supported", "kiểm chứng:", "xác minh nhận định")
    ):
        intents.append("claim_verification")
    if state.request.document_id:
        intents.append("document")
    if state.request.image_uri:
        intents.append("ml_inference")
    if state.request.patient_id and state.request.purpose in {
        "care_summary",
        "medical_knowledge",
        "appointment_booking",
    }:
        intents.append("patient")
    if state.request.booking_proposal_id:
        intents.append("booking_status")
    elif state.request.purpose == "appointment_booking":
        intents.append("booking")
    if "fhir" in message or "patient record" in message:
        intents.append("fhir")
    elif any(
        term in message
        for term in ("latest", "current", "public health", "web search", "tìm trên web", "thông tin mới nhất")
    ):
        intents.append("web_search")
    if (
        (
            not intents
            or any(term in message for term in ("evidence", "guideline", "knowledge", "clinical guide", "what does"))
        )
        and "claim_verification" not in intents
        and "knowledge_graph" not in intents
    ):
        intents.insert(0, "rag")
    intents = list(dict.fromkeys(intents))
    return {"intents": intents, "intent": "multi" if len(intents) > 1 else intents[0]}


def build_plan(state: AgentState, registry: ToolRegistry) -> dict:
    plan: list[PlanStep] = []
    mapping = {
        "knowledge_graph": ("knowledge_graph_lookup", "approved_graph_evidence_lookup"),
        "rag": ("rag", "medical_knowledge"),
        "web_search": ("web_search", "public_information"),
        "ml_inference": ("ml_inference", "vision_inference"),
        "document": (
            "document_analysis"
            if registry.has("document_analysis") and "documents:read" in state.request.scopes
            else "document_metadata",
            "document_analysis"
            if registry.has("document_analysis") and "documents:read" in state.request.scopes
            else "document_metadata",
        ),
        "fhir": ("fhir", "healthcare_record"),
        "claim_verification": ("claim_verification", "evidence_based_claim_verification"),
        "patient": ("get_patient_summary", "authorized_patient_context_summary"),
        "booking_status": ("get_booking_proposal_status", "booking_proposal_status"),
    }
    for intent in state.intents:
        if intent == "booking":
            plan.extend(
                [
                    PlanStep(specialist="search_specialties", reason_code="specialty_discovery"),
                    PlanStep(specialist="find_doctors", reason_code="doctor_discovery"),
                    PlanStep(specialist="get_available_slots", reason_code="availability_discovery"),
                    PlanStep(specialist="create_booking_proposal", reason_code="non_binding_booking_proposal"),
                ]
            )
            continue
        specialist, reason = mapping[intent]
        if (
            intent == "rag"
            and registry.has("knowledge_graph_lookup")
            and {"kg:read", "rag:read"}.issubset(state.request.scopes)
            and RELATIONAL.search(state.request.message)
        ):
            specialist, reason = "knowledge_graph_lookup", "relational_evidence_probe_with_dense_fallback"
        if intent == "knowledge_graph" and not registry.has(specialist) and registry.has("rag"):
            specialist, reason = "rag", "graph_unavailable_dense_fallback"
        plan.append(PlanStep(specialist=specialist, reason_code=reason))
        if intent == "rag" and registry.has("evidence_validation"):
            plan.append(
                PlanStep(
                    specialist="evidence_validation",
                    reason_code="citation_and_governance_validation",
                )
            )
            if registry.has("claim_verification") and "claims:verify" in state.request.scopes:
                plan.append(
                    PlanStep(
                        specialist="claim_verification",
                        reason_code="semantic_claim_verification",
                    )
                )
    return {"plan": plan, "status": "running"}


def dispatch_step(
    state: AgentState,
    registry: ToolRegistry,
    policy_engine: ClinicalPolicyEngine | None = None,
) -> dict:
    if (
        state.step_index >= len(state.plan)
        or state.step_count >= state.request.max_steps
        or len(state.tools_called) >= state.request.max_tool_calls
        or (state.deadline_monotonic and time.monotonic() >= state.deadline_monotonic)
    ):
        return {
            "selected_tool": None,
            "error_code": "execution_budget_exhausted",
            "policy_decisions": [*state.policy_decisions, "execution_budget_exhausted"],
        }
    tool_name = state.plan[state.step_index].specialist
    decision = registry.authorize(tool_name=tool_name, request=state.request)
    policy = (policy_engine or ClinicalPolicyEngine()).authorize_tool(tool_name=tool_name, request=state.request)
    if not policy.allowed:
        decision = decision.model_copy(update={"allowed": False, "reason": policy.reason})
    return {
        "selected_tool": tool_name,
        "authorization": [*state.authorization, decision],
        "policy_decisions": [*state.policy_decisions, policy.reason],
    }


def execute_specialist(state: AgentState, registry: ToolRegistry) -> dict:
    if state.selected_tool is None:
        result = ToolResult(
            tool_name="supervisor",
            status="rejected",
            data={"reason": "execution budget exhausted"},
            error_code="execution_budget_exhausted",
        )
        return {"tool_results": [*state.tool_results, result], "status": "verifying"}
    result = registry.execute(
        tool_name=state.selected_tool,
        request=state.request,
        context=SpecialistContext(prior_results=state.tool_results),
    )
    existing_ids = {item.chunk_id for item in state.citations}
    plan = list(state.plan)
    if (
        state.selected_tool == "knowledge_graph_lookup"
        and (
            result.status == "success" or result.error_code in {"insufficient_evidence", "dependency_error", "timeout"}
        )
        and result.data.get("decision") not in {"clarify", "refuse"}
        and registry.has("rag")
        and "rag:read" in state.request.scopes
        and "rag" not in state.tools_called
        and not any(step.specialist == "rag" for step in plan)
        and state.step_count + 1 < state.request.max_steps
        and len(state.tools_called) + 1 < state.request.max_tool_calls
    ):
        plan.append(
            PlanStep(
                specialist="rag",
                reason_code="graph_grounded_rag" if result.status == "success" else "graph_dense_fallback",
            )
        )
        if registry.has("evidence_validation"):
            plan.append(PlanStep(specialist="evidence_validation", reason_code="citation_and_governance_validation"))
    return {
        "plan": plan,
        "tool_results": [*state.tool_results, result],
        "citations": [*state.citations, *[item for item in result.citations if item.chunk_id not in existing_ids]],
        "tools_called": [*state.tools_called, state.selected_tool],
        "step_count": state.step_count + 1,
        "step_index": state.step_index + 1,
        "error_code": result.error_code if result.status != "success" else state.error_code,
    }


def aggregate_results(state: AgentState) -> dict:
    references = list(state.evidence_refs)
    if state.tool_results and state.tool_results[-1].tool_name in {
        "evidence_validation",
        "claim_verification",
        "document_analysis",
    }:
        for item in state.tool_results[-1].data.get("evidence_refs", []):
            reference = EvidenceReference.model_validate(item)
            if reference.document_id not in {existing.document_id for existing in references}:
                references.append(reference)
    return {"evidence_refs": references}


def route_after_aggregate(state: AgentState) -> str:
    if (
        state.tool_results
        and state.tool_results[-1].status != "success"
        and not (
            state.tool_results[-1].tool_name == "knowledge_graph_lookup"
            and state.step_index < len(state.plan)
            and state.plan[state.step_index].reason_code == "graph_dense_fallback"
        )
    ):
        return "verify"
    if state.step_index < len(state.plan):
        if (
            state.step_count >= state.request.max_steps
            or len(state.tools_called) >= state.request.max_tool_calls
            or (state.deadline_monotonic and time.monotonic() >= state.deadline_monotonic)
        ):
            return "verify"
        return "dispatch"
    return "verify"


def apply_clinical_policy(state: AgentState, policy: ClinicalPolicy) -> dict:
    budget_exhausted = state.step_index < len(state.plan) and (
        state.step_count >= state.request.max_steps
        or len(state.tools_called) >= state.request.max_tool_calls
        or (state.deadline_monotonic and time.monotonic() >= state.deadline_monotonic)
    )
    if budget_exhausted:
        from medical_ai.agents.domain.models import AgentResponse, ClinicalSafetyState

        reason = "The bounded workflow execution budget was exhausted."
        response = AgentResponse(
            answer="I cannot complete the requested workflow within the configured safety limits.",
            citations=[],
            escalated=True,
            escalation_reason=reason,
            request_id=state.request.request_id,
            workflow_id=state.workflow_id,
            status="refused",
            steps_completed=state.step_count,
            specialists_used=state.tools_called,
            error_code="execution_budget_exhausted",
        )
        return {
            "safety": ClinicalSafetyState(escalated=True, reason=reason),
            "response": response,
            "status": "refused",
            "error_code": "execution_budget_exhausted",
        }
    safety, response = policy.evaluate(
        request=state.request,
        tool_results=state.tool_results,
        citations=state.citations,
    )
    status = "completed" if not response.escalated else "refused"
    response = response.model_copy(
        update={
            "workflow_id": state.workflow_id,
            "status": "pending_review" if response.requires_clinician_review else status,
            "steps_completed": state.step_count,
            "specialists_used": state.tools_called,
            "error_code": state.error_code,
            "evidence_refs": state.evidence_refs,
        }
    )
    return {"safety": safety, "response": response, "status": response.status}


# Compatibility wrappers retained for AI-01 callers and focused tests.
def route_intent(state: AgentState) -> dict:
    result = classify_intent(state)
    return {"intent": result["intent"]}


def select_tool(state: AgentState, registry: ToolRegistry, policy_engine: ClinicalPolicyEngine | None = None) -> dict:
    if state.plan:
        return dispatch_step(state, registry, policy_engine)
    if state.step_count >= state.request.max_steps or len(state.tools_called) >= state.request.max_tool_calls:
        return {"selected_tool": None, "policy_decisions": [*state.policy_decisions, "execution_budget_exhausted"]}
    mapping = {"rag": "rag", "web_search": "web_search", "ml_inference": "ml_inference", "fhir": "fhir"}
    tool_name = mapping.get(state.intent or "rag", "rag")
    decision = registry.authorize(tool_name=tool_name, request=state.request)
    policy = (policy_engine or ClinicalPolicyEngine()).authorize_tool(tool_name=tool_name, request=state.request)
    if not policy.allowed:
        decision = decision.model_copy(update={"allowed": False, "reason": policy.reason})
    return {
        "selected_tool": tool_name,
        "authorization": [*state.authorization, decision],
        "policy_decisions": [*state.policy_decisions, policy.reason],
    }


def execute_tool(state: AgentState, registry: ToolRegistry) -> dict:
    return execute_specialist(state, registry)
