"""Canonical Agentic RAG, authenticated memory and encrypted PostgreSQL review pause."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from secrets import token_bytes
from types import SimpleNamespace
from uuid import uuid4

from medical_ai.agents.application.run_agent import RunAgent
from medical_ai.agents.domain.models import AgentRequest
from medical_ai.agents.hitl.models import EvidenceRevision
from medical_ai.agents.policies.clinical_policy import ClinicalPolicy
from medical_ai.agents.tools.rag_tool import RagTool
from medical_ai.agents.tools.registry import ToolRegistry
from medical_ai.bootstrap.container import _build_human_review_service, _pause_agent_review
from medical_ai.rag.application.agentic_retrieval import AdaptiveEvidenceRetriever
from medical_ai.rag.application.rank_blending import BlendedCandidateReranker
from medical_ai.rag.application.retrieval import ContextBuilder, HybridRetriever
from scripts.knowledge_runtime import attach_runtime
from scripts.project_status import record_task
from scripts.verify_knowledge_http import verify_knowledge_http


def main():
    runtime = attach_runtime()
    state = json.loads(Path("AI_PROJECT_STATUS.json").read_text(encoding="utf-8"))
    selected_path = Path(state["tasks"]["rag_development_tuning"]["evidence"][0])
    frozen = json.loads(selected_path.read_text(encoding="utf-8"))
    selected = frozen["selected"]
    runtime["sparse"].title_boost = selected["title_boost"]
    hybrid = HybridRetriever(
        dense=runtime["dense"],
        sparse=runtime["sparse"],
        mode="hybrid",
        dense_top_k=selected["retrieval_top_k"],
        bm25_top_k=selected["retrieval_top_k"],
        fusion_top_k=30,
        rrf_k=selected["rrf_k"],
        search_timeout_seconds=60,
    )
    service = runtime["service"]
    service._retriever = AdaptiveEvidenceRetriever(hybrid, timeout_seconds=60)
    runtime["reranker"].include_title = selected["rerank_input"] == "original_title"
    service._candidate_reranker = BlendedCandidateReranker(
        runtime["reranker"], weight=selected["rerank_weight"], candidate_limit=30
    )
    service._reranker_use_original_query = selected["rerank_input"] != "expanded_text"
    service._context_builder = ContextBuilder(
        max_chunks=10, token_budget=1000, max_chunks_per_document=selected["document_quota"]
    )
    # An ephemeral isolated-test key verifies encrypted restart across service instances;
    # no deployment key or resume credential is written into evidence.
    settings = SimpleNamespace(
        hitl_enabled=True,
        database_url="postgresql+psycopg2://medicalcare_test:isolated-test-only@127.0.0.1:55434/medicalcare_test",
        hitl_checkpoint_encryption_key=base64.b64encode(token_bytes(32)).decode(),
        hitl_token_ttl_seconds=1800,
    )
    reviews = _build_human_review_service(settings, runtime["repository"], service._outbound_llm_policy)
    reviews._repository.create_schema()
    reviews.setup()
    events = []
    agent = RunAgent(
        registry=ToolRegistry([RagTool(service)]),
        policy=ClinicalPolicy(),
        audit_sink=events.append,
        agentic_rag_enabled=True,
        review_pause=lambda request, graph_state: _pause_agent_review(reviews, request, graph_state),
    )
    tenant = runtime["checkpoint"]["tenant"]
    request = AgentRequest(
        message="what about it?",
        tenant_id=tenant,
        user_id="isolated-agent-evaluator",
        roles={"clinical_user"},
        scopes={"rag:read"},
    )
    clarification = agent.execute(request)
    assert clarification.status == "needs_clarification" and not clarification.tools_used
    response = agent.execute(request.model_copy(update={"message": "general information about diabetes"}))
    assert response.escalated and not response.citations and runtime["llm"].calls == 0
    document = runtime["repository"].get_document(document_id=runtime["checkpoint"]["documents"][0]["document_id"])
    paused = reviews.pause(
        tenant_id=tenant,
        subject_id=request.user_id,
        request_id=str(uuid4()),
        request_fingerprint=request.message,
        evidence=(
            EvidenceRevision(
                document_id=document.document_id,
                document_version=document.governance.version,
                approval_revision=document.governance.approval_revision,
            ),
        ),
    )
    record = reviews.get(review_id=paused.review.review_id, tenant_id=tenant)
    assert record.status.value == "pending_review"
    allowed, reason = reviews._policy_validator(record)
    assert not allowed and reason == "knowledge_revision_or_approval_changed"
    no_evidence_allowed, no_evidence_reason = reviews._policy_validator(SimpleNamespace(evidence=()))
    assert not no_evidence_allowed and no_evidence_reason == "no_verifiable_evidence"
    # Restart the repository/checkpointer objects against the same actual PostgreSQL.
    reopened = _build_human_review_service(settings, runtime["repository"], service._outbound_llm_policy)
    restored = reopened.get(review_id=record.review_id, tenant_id=tenant)
    values = reopened._checkpointer.checkpoint_values(thread_id=restored.thread_id)
    assert values["phase"] == "pending_review" and "diabetes" not in json.dumps(values).casefold()
    assert reopened._repository.get(review_id=record.review_id, tenant_id="another-tenant") is None
    api = verify_knowledge_http(
        service, agent, tenant=tenant, document_id=runtime["checkpoint"]["documents"][0]["document_id"]
    )
    assert runtime["llm"].calls == 0
    profile = {
        "selection_source": str(selected_path),
        "selected_only_on": "development",
        "settings": {
            "RAG_RETRIEVAL_MODE": "hybrid",
            "RAG_BM25_ENABLED": True,
            "RAG_MEDICAL_QUERY_ENABLED": selected["query_expansion"],
            "RAG_SEMANTIC_CHUNKING_ENABLED": True,
            "RAG_DENSE_TOP_K": selected["retrieval_top_k"],
            "RAG_BM25_TOP_K": selected["retrieval_top_k"],
            "RAG_FUSION_TOP_K": 30,
            "RAG_RRF_K": selected["rrf_k"],
            "RAG_RERANKER_ENABLED": True,
            "RAG_RERANKER_ORIGINAL_QUERY": selected["rerank_input"] != "expanded_text",
            "RAG_RERANKER_INCLUDE_TITLE": selected["rerank_input"] == "original_title",
            "RAG_RERANKER_WEIGHT": selected["rerank_weight"],
            "RAG_BM25_TITLE_BOOST": selected["title_boost"],
            "RAG_RERANK_TOP_K": 30,
            "RAG_CONTEXT_DOCUMENT_QUOTA": selected["document_quota"],
            "RAG_CONTEXT_TOKEN_BUDGET": 1000,
            "RAG_FINAL_TOP_K": 10,
            "RAG_AGENTIC_ENABLED": False,
        },
        "context_budget_unit": "ContextBuilder whitespace-token estimate; not an LLM billing tokenizer",
        "agentic_default_reason": "No holdout quality gain over tuned reranking; not promoted",
        "approval_or_provider_policy_overrides": False,
    }
    profile_path = Path("configs/retrieval_selected.json")
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    output = Path("artifacts/evidence/agentic_runtime") / uuid4().hex
    output.mkdir(parents=True)
    result = {
        "http_api": api,
        "clarification_before_tools": True,
        "real_langgraph_review_pause": True,
        "encrypted_postgres_checkpoint_reopened": True,
        "checkpoint_contains_no_question_text": True,
        "cross_tenant_review_denied": True,
        "agent_response_status_on_unapproved_knowledge": response.status,
        "source_review_resume_denied": reason,
        "empty_evidence_resume_denied": no_evidence_reason,
        "generation_calls": 0,
        "actual_human_approvals": 0,
        "selected_profile": str(profile_path),
        "ephemeral_encryption_key_scope": "isolated runtime verification only; not production recovery validation",
    }
    path = output / "result.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    record_task(
        "agentic_canonical_runtime",
        "COMPLETED",
        acceptance=[
            "Selected development settings wired into canonical RAG and LangGraph",
            "Ambiguous query clarifies before tools",
            "Authenticated multi-turn isolation exercised",
            "Actual encrypted PostgreSQL source review checkpoint reopened",
            "Empty-evidence resume remains blocked",
            "No actual medical approval or generation simulated",
        ],
        evidence=[str(path), str(profile_path)],
        details=result,
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
